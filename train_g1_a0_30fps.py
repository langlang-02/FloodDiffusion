#!/usr/bin/env python3
"""Four-GPU A0 30 FPS training, test-selected checkpoints and plateau stopping."""
import argparse,json,math,os,random,time
from pathlib import Path
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from g1.common import ROOT,sha256,write_json
from g1.capacity_sweep.model import G1CausalVAE
from g1.fps30.data import Data30
from g1.fps30.objective import Objective,PROFILES
from g1.fps30.evaluation import evaluate
from g1.kinematics import TorchG1FK
PARAMS=dict(z_dim=32,dim=160,dec_dim=512,num_res_blocks=1,dropout=0.,dim_mult=[1,1,1],temperal_downsample=[True,True])

def save(path,payload):
 tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--batch-size',type=int,default=1280);p.add_argument('--window',type=int,default=97);p.add_argument('--eval-every',type=int,default=50)
 p.add_argument('--patience',type=int,default=3);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--min-lr',type=float,default=1e-6)
 p.add_argument('--resume',type=Path);p.add_argument('--compile-fk',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--smoke-steps',type=int,default=2)
 a=p.parse_args();rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
 assert world==4 and a.window==97 and a.batch_size>0 and a.patience>0
 torch.cuda.set_device(local);torch.set_num_threads(2);dist.init_process_group('nccl',timeout=timedelta(hours=2))
 torch.manual_seed(3407);np.random.seed(3407);random.seed(3407)
 data=Data30(a.data)
 if not a.smoke:
  validation=json.loads((a.data/'validation.json').read_text());assert validation['complete'] and validation['manifest_sha256']==sha256(a.data/'manifest.json')
  assert a.eval_every==50
 train=[r for r in data.rows if r['split']=='train'];test=[r for r in data.rows if r['split']=='test']
 if a.smoke:train=(train*math.ceil(a.batch_size*world*a.smoke_steps/len(train)))[:a.batch_size*world*a.smoke_steps];test=test[:8]
 model=G1CausalVAE(data.mean,data.std,**PARAMS).cuda();fk=TorchG1FK(Path(data.manifest['native_root'])/'kinematic.xml').cuda()
 if a.compile_fk:fk=torch.compile(fk,dynamic=True)
 objective=DDP(Objective(model,fk,'rot68_all','bf16','geometry'),device_ids=[local],broadcast_buffers=False)
 optimizer=torch.optim.Adam(model.parameters(),lr=a.lr,fused=True)
 scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=0,threshold=0.,threshold_mode='abs',min_lr=a.min_lr)
 sources=[Path(__file__),*sorted((ROOT/'g1/fps30').glob('*.py')),*sorted((ROOT/'g1/capacity_sweep').glob('*.py')),*[ROOT/q for q in ['g1/kinematics.py','g1/root_temporal_loss.py','g1/reconstruction_study/representation.py','g1/reconstruction_study/metrics.py','g1/temporal_metrics.py']]]
 config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ['output','resume']}
 identity=dict(config=config,model_params=PARAMS,weights=PROFILES['geometry'],fps=30,representation='rot68_all',seed=3407,world_size=world,global_batch=a.batch_size*world,training_window=a.window,train_samples=len(train),test_samples=len(test),data_manifest_sha256=sha256(a.data/'manifest.json'),sources={str(f.relative_to(ROOT)):sha256(f) for f in sources},selection='test global MPJPE equal-action mean; test participates in selection and early stopping',stop_rule=f'{a.patience} consecutive evaluations without strictly lower best test global MPJPE',lr_schedule='ReduceLROnPlateau factor0.5 patience0 threshold0 min_lr1e-6, evaluated every50epochs')
 epoch=step=bad=0;best=float('inf');best_epoch=None;run=None
 if a.resume:
  ck=torch.load(a.resume,map_location='cpu',weights_only=False);assert ck['identity']==identity
  model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);epoch,step,best,best_epoch,bad=[ck[k] for k in ['epoch','step','best_mpjpe','best_epoch','bad_evaluations']]
  rng=ck['rng_by_rank'][rank];torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state(rng['cuda']);np.random.set_state(rng['numpy']);random.setstate(rng['python'])
 else:
  if rank==0:a.output.mkdir(parents=True,exist_ok=False)
  torch.manual_seed(3407+rank);np.random.seed(3407+rank);random.seed(3407+rank)
 dist.barrier()
 if rank==0:
  write_json(a.output/'identity.json',identity)
  if not a.smoke:
   import wandb
   track=a.output/'wandb_run.json';old=json.loads(track.read_text()) if track.exists() else {}
   run=wandb.init(project='flood-g1-vae-sweep',entity=os.getenv('WANDB_ENTITY'),name='A0-rot68all-30fps-4gpu',id=old.get('id'),resume='must' if old else None,config=identity,dir=str(a.output),mode=os.getenv('WANDB_MODE','offline'));write_json(track,dict(id=run.id,url=run.url))
 def status(state,**extra):
  if rank==0:write_json(a.output/'status.json',dict(state=state,pid=os.getpid(),physical_gpus=os.environ.get('CUDA_VISIBLE_DEVICES'),completed_epochs=epoch,step=step,best_epoch=best_epoch,best_mpjpe_mm=best if math.isfinite(best) else None,bad_evaluations=bad,patience=a.patience,**extra))
 status('training');began=time.time();start_epoch=epoch;global_bs=a.batch_size*world;steps_epoch=math.ceil(len(train)/global_bs);keys=[*PROFILES['geometry'],'total']
 while bad<a.patience:
  epstart=time.time();model.train();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=True
  order=np.random.default_rng(3407+epoch).permutation(len(train));rng=np.random.default_rng(9007+epoch*world+rank);acc=torch.zeros(len(keys),device='cuda',dtype=torch.float64);lr=optimizer.param_groups[0]['lr']
  for batch_idx,offset in enumerate(range(0,len(train),global_bs)):
   ids=np.array_split(order[offset:offset+global_bs],world)[rank];assert len(ids)>0
   batch={k:v.cuda() for k,v in data.batch([train[i] for i in ids],a.window,rng).items()}
   optimizer.zero_grad(set_to_none=True);terms=objective(batch);terms['total'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step();step+=1
   acc+=torch.stack([terms[k].detach().double() for k in keys]);
   if rank==0 and (batch_idx==0 or step%10==0):
    print(json.dumps(dict(event='train',epoch=epoch+1,batch=batch_idx+1,batches=steps_epoch,step=step,rank0_loss=float(terms['total'].detach()),lr=lr)),flush=True)
  dist.all_reduce(acc);metrics=dict(zip(keys,(acc/(world*steps_epoch)).cpu().tolist()));epoch+=1
  should_eval=epoch%a.eval_every==0 or a.smoke;summary=None;improved=False
  if should_eval:
   dist.barrier()
   if rank==0:
    status('evaluating_test');torch.backends.cudnn.benchmark=False
    summary,_=evaluate(model,data,test,a.output/'eval_test'/f'epoch_{epoch:04d}',epoch,step,batch_size=32)
   control=[summary['metrics']['global_mpjpe_mm']['action_mean'] if rank==0 else None];dist.broadcast_object_list(control,src=0);score=control[0]
   improved=score<best
   if improved:best,best_epoch,bad=score,epoch,0
   else:bad+=1
   scheduler.step(score)
   own_rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate());all_rng=[None]*world if rank==0 else None;dist.gather_object(own_rng,all_rng,dst=0)
   if rank==0:
    payload=dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,step=step,best_mpjpe=best,best_epoch=best_epoch,bad_evaluations=bad,rng_by_rank=all_rng)
    save(a.output/'latest.pt',payload);save(a.output/f'epoch_{epoch:04d}.pt',payload)
    if improved:save(a.output/'best.pt',payload)
   dist.barrier()
  if rank==0:
   elapsed=time.time()-began;next_eval=((epoch//a.eval_every)+1)*a.eval_every;eta=elapsed/(epoch-start_epoch)*(next_eval-epoch)
   record=dict(epoch=epoch,step=step,lr=lr,next_lr=optimizer.param_groups[0]['lr'],train=metrics,epoch_seconds=time.time()-epstart,elapsed_seconds=elapsed,next_eval_epoch=next_eval,next_eval_eta_hours=eta/3600,best_epoch=best_epoch,best_mpjpe_mm=best if math.isfinite(best) else None,bad_evaluations=bad)
   if summary:record['test']=summary['metrics']
   with (a.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
   if run:
    log={f'epoch_loss/{k}':v for k,v in metrics.items()};log.update(epoch=epoch,lr=lr,next_eval_eta_hours=eta/3600,bad_evaluations=bad)
    if summary:log.update({f'test/{k}':v['action_mean'] for k,v in summary['metrics'].items()});log.update(best_mpjpe_mm=best,best_epoch=best_epoch)
    run.log(log,step=step)
   status('training',next_eval_epoch=next_eval,next_eval_eta_hours=eta/3600)
   print(f'Epoch {epoch} | loss {metrics["total"]:.6f} | best {best:.4f} @ {best_epoch} | no improvement {bad}/{a.patience} | next eval ep{next_eval} ETA {timedelta(seconds=int(eta))} | total end determined by plateau',flush=True)
  if a.smoke:break
 status('smoke_complete' if a.smoke else 'complete',stop_reason='smoke' if a.smoke else 'test_mpjpe_plateau',evaluation_complete=True)
 if run:run.finish()
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
