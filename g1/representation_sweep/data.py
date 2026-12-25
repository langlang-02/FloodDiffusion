"""Memory-mapped contiguous frames with vectorized random-crop batching."""
import json
from pathlib import Path
import numpy as np
import torch
from g1.common import sha256
from .representations import SPECS

class PackedData:
 def __init__(self,path,kind):
  self.path=Path(path);self.kind=kind;self.manifest=json.loads((self.path/'manifest.json').read_text())
  if not self.manifest['complete'] or self.manifest['specs']!=SPECS:raise ValueError('Incomplete/incompatible packed data')
  if self.manifest['source_adapter_sha256']!=sha256(Path(__file__).with_name('representations.py')):raise ValueError('Adapter source changed')
  self.rows=json.loads((self.path/'rows.json').read_text());self.by_id={r['id']:r for r in self.rows}
  self.feature=np.load(self.path/f'{kind}.npy',mmap_mode='r');self.native=np.load(self.path/'native.npy',mmap_mode='r');self.contact=np.load(self.path/'contact.npy',mmap_mode='r')
  self.mean=np.load(self.path/f'{kind}_mean.npy');self.std=np.load(self.path/f'{kind}_std.npy')
 def batch(self,rows,window=None,rng=None):
  lens=np.array([r['frames'] for r in rows]);starts=np.zeros(len(rows),dtype='int64')
  if window is not None:
   starts=(rng.random(len(rows))*np.maximum(lens-window+1,1)).astype('int64');lens=np.minimum(lens,window)
  length=window if window is not None else int(lens.max())
  offsets=np.array([r['offset'] for r in rows])+starts
  indices=offsets[:,None]+np.minimum(np.arange(length)[None],lens[:,None]-1)
  native=np.array(self.native[indices]);feature=np.array(self.feature[indices]);contact=np.array(self.contact[indices])
  # First 6D column is already a unit vector in native input.
  yaw=np.arctan2(native[:,0,4],native[:,0,3])
  anchors=np.concatenate((native[:,0,:3],yaw[:,None]),-1).astype('float32')
  return {k:torch.from_numpy(v) for k,v in dict(feature=feature,native=native,contact=contact,anchor=anchors,length=lens,eligible=np.array([r['foot_contact_eligible'] for r in rows],dtype=bool)).items()}
