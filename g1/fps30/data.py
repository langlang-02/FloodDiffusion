"""Packed 30 FPS rot68_all data; deltas computed before random crops."""
import json
from pathlib import Path
import numpy as np
import torch
from g1.common import sha256

class Data30:
 kind='rot68_all'
 def __init__(self,path):
  self.path=Path(path);self.manifest=json.loads((self.path/'manifest.json').read_text())
  assert self.manifest['complete'] and self.manifest['fps']==30
  self.rows=json.loads((self.path/'rows.json').read_text());self.by_id={r['id']:r for r in self.rows}
  self.mean=np.load(self.path/'mean.npy');self.std=np.load(self.path/'std.npy')
  self.arrays={k:np.load(self.path/f'{k}.npy',mmap_mode='r') for k in ['native','feature','contact']}
  assert self.mean.shape==self.std.shape==(68,)
 def batch(self,rows,window=None,rng=None):
  lens=np.array([r['frames'] for r in rows]);starts=np.zeros(len(rows),dtype='int64')
  if window is not None:
   starts=(rng.random(len(rows))*np.maximum(lens-window+1,1)).astype('int64');lens=np.minimum(lens,window)
  length=window or int(lens.max());offset=np.array([r['offset'] for r in rows])+starts
  idx=offset[:,None]+np.minimum(np.arange(length)[None],lens[:,None]-1)
  result={k:np.array(a[idx],dtype='float32') for k,a in self.arrays.items()}
  native=result['native'];yaw=np.arctan2(native[:,0,4],native[:,0,3]);result['anchor']=np.concatenate((native[:,0,:3],yaw[:,None]),-1).astype('float32')
  result.update(length=lens,eligible=np.array([r['foot_contact_eligible'] for r in rows],dtype=bool))
  return {k:torch.from_numpy(v) for k,v in result.items()}
