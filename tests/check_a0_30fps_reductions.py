"""Check distributed masked loss gradients against one concatenated reference."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from g1.fps30.reductions import masked_huber
from g1.root_temporal_loss import angular_velocity,temporal_terms
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);dist.init_process_group('gloo')
x=torch.arange(1,13,dtype=torch.float32).reshape(4,3)/10;mask=torch.tensor([[1,0,1],[1,1,1],[0,0,0],[1,0,0]],dtype=torch.bool)
w=torch.tensor(.4,requires_grad=True);indices=list(range(rank,4,world));loss=masked_huber(w*x[indices],torch.zeros_like(x[indices]),mask[indices]);loss.backward();grad=w.grad.clone();dist.all_reduce(grad);grad/=world
reference=torch.tensor(.4,requires_grad=True);error=torch.nn.functional.huber_loss(reference*x,torch.zeros_like(x),reduction='none');(error*mask).sum().div(mask.sum()).backward();torch.testing.assert_close(grad,reference.grad)
# Physical derivative scaling: same angular increments correspond to 1.5x speed at30 vs20Hz.
t=torch.arange(6,dtype=torch.float32);yaw=.01*t*t;c=yaw.cos();s=yaw.sin();z=torch.zeros_like(c);one=torch.ones_like(c);rotation=torch.stack([c,-s,z,s,c,z,z,z,one],-1).reshape(1,6,3,3)
v20=angular_velocity(rotation,20.);v30=angular_velocity(rotation,30.);torch.testing.assert_close(v30,v20*1.5)
a20=torch.diff(v20,dim=1)*20;a30=torch.diff(v30,dim=1)*30;torch.testing.assert_close(a30,a20*2.25)
if rank==0:print('PASS global masked DDP gradient equals concatenated reference; 30Hz velocity/acceleration units scale correctly',flush=True)
dist.destroy_process_group()
