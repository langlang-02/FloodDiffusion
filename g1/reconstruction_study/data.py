"""Reference existing seed mmap; only materialize extra PartyMimic arrays."""
import json
from pathlib import Path
import numpy as np
import torch
from g1.common import sha256
from g1.representation_sweep.data import PackedData

class StudyData:
 def __init__(self,extra,kind='rot69',mixed=False):
  self.extra_path=Path(extra);self.kind=kind;self.mixed=mixed
  m=json.loads((self.extra_path/'manifest.json').read_text());assert m['complete']
  assert kind in ('rot69','rot68_all','dart223') and not (mixed and kind!='rot69')
  self.base=PackedData(m['seed_base'],'dart223' if kind=='dart223' else 'rot69');assert m['seed_manifest_sha256']==sha256(self.base.path/'manifest.json')
  self.manifest=self.base.manifest;self.rows=[dict(r,store='seed') for r in self.base.rows]
  if mixed:self.rows+=json.loads((self.extra_path/'rows.json').read_text())
  self.by_id={r['id']:r for r in self.rows};assert len(self.by_id)==len(self.rows)
  self.arrays={k:np.load(self.extra_path/f'{k}.npy',mmap_mode='r') for k in ['native','contact','rot69']}
  if kind=='rot68_all':
   assert not mixed
   self.mean=np.load(self.extra_path/'rot68_all_mean.npy');self.std=np.load(self.extra_path/'rot68_all_std.npy')
  elif mixed:self.mean=np.load(self.extra_path/'mixed_rot69_mean.npy');self.std=np.load(self.extra_path/'mixed_rot69_std.npy')
  else:self.mean=self.base.mean;self.std=self.base.std
 def batch(self,rows,window=None,rng=None):
  lens=np.array([r['frames'] for r in rows]);starts=np.zeros(len(rows),dtype='int64')
  if window is not None:starts=(rng.random(len(rows))*np.maximum(lens-window+1,1)).astype('int64');lens=np.minimum(lens,window)
  length=window or int(lens.max());result={k:np.empty((len(rows),length,d),dtype='float32') for k,d in [('native',38),('feature',self.base.feature.shape[1]),('contact',2)]}
  for store in ['seed','extra']:
   ids=np.array([i for i,r in enumerate(rows) if r['store']==store],dtype='int64')
   if not len(ids):continue
   offset=np.array([rows[i]['offset'] for i in ids])+starts[ids];indices=offset[:,None]+np.minimum(np.arange(length)[None],lens[ids,None]-1)
   arrays={'native':self.base.native,'feature':self.base.feature,'contact':self.base.contact} if store=='seed' else {'native':self.arrays['native'],'feature':self.arrays['rot69'],'contact':self.arrays['contact']}
   for k,arr in arrays.items():result[k][ids]=arr[indices]
  native=result['native'];yaw=np.arctan2(native[:,0,4],native[:,0,3]);result['anchor']=np.concatenate((native[:,0,:3],yaw[:,None]),-1).astype('float32')
  if self.kind=='rot68_all':
   result['feature']=result['feature'][...,:68].copy();result['feature'][...,58:64]=native[...,3:9]
  result.update(length=lens,eligible=np.array([r['foot_contact_eligible'] for r in rows],dtype=bool))
  return {k:torch.from_numpy(v) for k,v in result.items()}
