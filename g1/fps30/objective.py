"""Controlled baseline, geometry and root-trajectory loss ablations."""
import torch
from torch import nn
from .reductions import masked_huber, global_mean
from g1.kinematics import matrix_quaternion
from g1.root_temporal_loss import TEMPORAL_WEIGHTS,angular_velocity
from g1.kinematics import rot6d
from g1.representation_sweep.representations import decode as old_decode
from g1.reconstruction_study.representation import decode as decode_all
from g1.reconstruction_study.metrics import poses

PROFILES = {
 'baseline': dict(TEMPORAL_WEIGHTS),
 'geometry': dict(TEMPORAL_WEIGHTS,body_trans=1.,body_rot=.1,dof_pos=.1,
                  endpoint_pos=1.,endpoint_rot=.05),
 'trajectory': dict(TEMPORAL_WEIGHTS,root_pos=1.,root_displacement=1.),
}

def decode(feature,anchors,kind):
 return decode_all(feature,anchors) if kind=='rot68_all' else old_decode(feature,anchors,kind)

class Objective(nn.Module):
 def __init__(self,vae,fk,kind,precision='fp32',profile='baseline'):
  super().__init__();self.vae=vae;self.fk=fk;self.kind=kind;self.precision=precision;self.weights=PROFILES[profile]
 def forward(self,batch,sample=True):
  with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.precision=='bf16'):
   feature,mu,lv=self.vae.reconstruct(batch['feature'],sample=sample)
  feature,mu,lv=feature.float(),mu.float(),lv.float();pred=decode(feature,batch['anchor'],self.kind);gt=batch['native']
  valid=torch.arange(gt.shape[1],device=gt.device)[None]<batch['length'][:,None]
  pfk=self.fk(pred)
  with torch.no_grad():gfk=self.fk(gt)
  pq,gq=matrix_quaternion(pfk['body_rot']),matrix_quaternion(gfk['body_rot']);pq=torch.where((pq*gq).sum(-1,keepdim=True)<0,-pq,pq)
  mask=valid[...,None].expand_as(feature).clone()
  if self.kind=='dart223':mask[...,221:223]&=batch['eligible'][:,None,None]
  terms=dict(rec=masked_huber((feature-self.vae.mean)/self.vae.std,(batch['feature']-self.vae.mean)/self.vae.std,mask),body_trans=masked_huber(pfk['body_pos'],gfk['body_pos'],valid),body_rot=masked_huber(pq,gq,valid),dof_pos=masked_huber(pred[...,9:],gt[...,9:],valid))
  pairs=valid[:,1:]&valid[:,:-1]
  terms['dof_vel']=masked_huber(torch.diff(pred[...,9:],dim=1)*30,torch.diff(gt[...,9:],dim=1)*30,pairs)
  latent_valid=torch.arange(mu.shape[-1],device=gt.device)[None]<(1+(batch['length']-1+self.vae.downsample_factor-1)//self.vae.downsample_factor)[:,None]
  kl=.5*(mu.square()+lv.exp()-1-lv);terms['kl']=global_mean((kl*latent_valid[:,None]).sum(),latent_valid.sum()*mu.shape[1])
  gate=batch['contact'][...,None].to(gt);terms['foot_contact']=masked_huber(pfk['anchors'][...,self.fk_feet,:]*gate,gfk['anchors'][...,self.fk_feet,:]*gate,valid&batch['eligible'][:,None])
  terms.update(temporal_terms(pred,gt,batch['length']))
  if 'endpoint_pos' in self.weights:
   pp,pr=poses(pred,pfk);gp,gr=poses(gt,gfk)
   terms['endpoint_pos']=masked_huber(pp,gp,valid)
   # Squared chordal rotation error is smooth at identity and pi, unlike acos.
   chord=(pr-gr).square().sum((-1,-2))/8
   terms['endpoint_rot']=global_mean((chord*valid[...,None]).sum(),valid.sum()*5)
  if 'root_pos' in self.weights:
   terms['root_pos']=masked_huber(pred[...,:3],gt[...,:3],valid)
   terms['root_displacement']=masked_huber(pred[...,:3]-pred[:,:1,:3],gt[...,:3]-gt[:,:1,:3],valid)
  terms['total']=sum(self.weights[k]*terms[k] for k in self.weights)
  return terms
 @property
 def fk_feet(self):
  return self.fk.feet


def temporal_terms(pred,gt,lengths,fps=30.):
 valid=torch.arange(pred.shape[1],device=pred.device)[None]<lengths[:,None]
 pairs=valid[:,1:]&valid[:,:-1];triples=valid[:,2:]&valid[:,1:-1]&valid[:,:-2]
 pv=angular_velocity(rot6d(pred[...,3:9]),fps)
 with torch.no_grad():gv=angular_velocity(rot6d(gt[...,3:9]),fps)
 return dict(root_rot_vel=masked_huber(pv,gv,pairs),root_rot_acc=masked_huber(torch.diff(pv,dim=1)*fps,torch.diff(gv,dim=1)*fps,triples))
