"""DDP global valid-element means; DDP averages parameter gradients across ranks."""
import torch
import torch.distributed as dist
import torch.nn.functional as F

def global_mean(numerator,denominator):
 denominator=denominator.detach().to(dtype=numerator.dtype).clone()
 world=1
 if dist.is_available() and dist.is_initialized():
  world=dist.get_world_size();dist.all_reduce(denominator)
 return numerator*world/denominator.clamp_min(1)

def masked_huber(pred,target,valid):
 error=F.huber_loss(pred,target,reduction='none',delta=1.)
 while valid.ndim<error.ndim:valid=valid.unsqueeze(-1)
 valid=valid.expand_as(error)
 return global_mean((error*valid).sum(),valid.sum())
