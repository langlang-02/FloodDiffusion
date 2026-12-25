"""Common nine-term physical objective; BF16 is confined to VAE convolutions."""
from types import SimpleNamespace
import torch
from torch import nn
from g1.model import TextOpLoss,masked_huber
from g1.root_temporal_loss import TEMPORAL_WEIGHTS,temporal_terms
from .representations import decode

class Objective(nn.Module):
 def __init__(self,vae,fk,kind,precision='fp32'):
  super().__init__();self.vae=vae;self.criterion=TextOpLoss(fk);self.kind=kind;self.precision=precision
 def forward(self,batch,sample=True):
  with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.precision=='bf16'):
   pred,mu,lv=self.vae.reconstruct(batch['feature'],sample=sample)
  pred,mu,lv=pred.float(),mu.float(),lv.float();native=decode(pred,batch['anchor'],self.kind)
  normalizer=SimpleNamespace(mean=native.new_zeros(38),std=native.new_ones(38))
  terms=self.criterion(normalizer,native,batch['native'],mu,lv,batch['length'],batch['contact'],batch['eligible'])
  valid=torch.arange(pred.shape[1],device=pred.device)[None]<batch['length'][:,None]
  # Terrain-dependent contact labels must not leak into the feature reconstruction loss.
  mask=valid[...,None].expand_as(pred).clone()
  if self.kind in ('textop69','dart223'):
   start=5 if self.kind=='textop69' else 221
   mask[...,start:start+2]&=batch['eligible'][:,None,None]
  terms['rec']=masked_huber((pred-self.vae.mean)/self.vae.std,(batch['feature']-self.vae.mean)/self.vae.std,mask)
  terms.update(temporal_terms(native,batch['native'],batch['length']))
  terms['total']=sum(TEMPORAL_WEIGHTS[k]*terms[k] for k in TEMPORAL_WEIGHTS)
  return terms
