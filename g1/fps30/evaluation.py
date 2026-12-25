"""Same MoMask joint anchors, physical metrics, exact equal-clip aggregation."""
import csv,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from g1.common import G1Kinematics,metric_values,reduce_values,write_json
from g1.temporal_metrics import temporal_values
from .objective import decode
from g1.reconstruction_study.metrics import fivepoint_values
from g1.kinematics import TorchG1FK

@torch.inference_mode()
def evaluate(model,data,rows,output,epoch,step,batch_size=64):
 started=time.time();model.eval();torch_fk=TorchG1FK(Path(data.manifest['native_root'])/'kinematic.xml').cuda();fk=G1Kinematics(Path(data.manifest['native_root'])/'kinematic.xml');records=[];groups=defaultdict(list)
 for r in rows:groups[r['frames']].append(r)
 maxdiff=0.;checked=False
 for length,group in sorted(groups.items()):
  for start in range(0,len(group),batch_size):
   subset=group[start:start+batch_size];batch={k:v.cuda() for k,v in data.batch(subset).items()}
   # All evaluation FP32, TF32 disabled regardless of training precision.
   feature=model.reconstruct(batch['feature'],sample=False)[0];pred=decode(feature,batch['anchor'],data.kind)
   if not checked and len(subset)>1:
    single=model.reconstruct(batch['feature'][:1],sample=False)[0];maxdiff=float((single-feature[:1]).abs().max());torch.testing.assert_close(single,feature[:1],atol=2e-4,rtol=1e-4);checked=True
   error=torch.nn.functional.huber_loss((feature-model.mean)/model.std,(batch['feature']-model.mean)/model.std,reduction='none')
   mask=torch.ones_like(error,dtype=torch.bool)
   if data.kind in ('textop69','dart223'):
    contact_start=5 if data.kind=='textop69' else 221;mask[...,contact_start:contact_start+2]&=batch['eligible'][:,None,None]
   reconstruction=((error*mask).sum((1,2))/mask.sum((1,2))).cpu().numpy()
   five={k:v.mean(-1).cpu().numpy() for k,v in fivepoint_values(pred,batch['native'],torch_fk(pred),torch_fk(batch['native'])).items()}
   gt=batch['native'].cpu().numpy();pred=pred.cpu().numpy()
   for index,(row,g,p,rec_loss) in enumerate(zip(subset,gt,pred,reconstruction)):
    values=metric_values(g,p,fk.positions(g),fk.positions(p),30,fk.endpoints);values.update(temporal_values(g,p,fps=30.))
    rec=dict(sample_id=row['id'],frames=len(g),normalized_rec=float(rec_loss));rec.update({k:reduce_values(k,v) for k,v in values.items()})
    rec.update({k:float(v[index]) for k,v in five.items()})
    if not all(np.isfinite(v) for k,v in rec.items() if k!='sample_id'):raise FloatingPointError(row['id'])
    records.append(rec)
 records.sort(key=lambda r:r['sample_id']);assert len(records)==len(rows) and {r['sample_id'] for r in records}=={r['id'] for r in rows}
 summary=summarize(records,epoch,step);summary.update(seconds=time.time()-started,batch_single_checked=checked,batch_single_max_abs=maxdiff)
 output=Path(output);output.mkdir(exist_ok=False,parents=True)
 with (output/'per_sample.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
 write_json(output/'summary.json',summary)
 print(f"EVAL epoch={epoch} samples={len(rows)} MPJPE={summary['metrics']['global_mpjpe_mm']['action_mean']:.4f} root-relative={summary['metrics']['root_relative_mpjpe_mm']['action_mean']:.4f} seconds={time.time()-started:.1f}",flush=True)
 return summary,records

def summarize(records,epoch,step):
 metrics={}
 for k in records[0]:
  if k in ('sample_id','frames'):continue
  values=np.array([r[k] for r in records]);offset=2 if 'acceleration' in k else (1 if 'velocity' in k else 0)
  counts=np.array([max(r['frames']-offset,1) for r in records])
  pooled=np.sqrt(np.average(values**2,weights=counts)) if 'rmse' in k else np.average(values,weights=counts)
  if k=='root_fde_m':pooled=values.mean()
  metrics[k]=dict(action_mean=float(values.mean()),action_p95=float(np.percentile(values,95)),pooled=float(pooled))
 return dict(complete=True,epoch=epoch,step=step,samples=len(records),frames=sum(r['frames'] for r in records),metrics=metrics)
