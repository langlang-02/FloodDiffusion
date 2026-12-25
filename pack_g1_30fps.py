#!/usr/bin/env python3
import argparse,json,time
from pathlib import Path
import numpy as np
from g1.common import sha256,write_json
from g1.reconstruction_study.representation import encode

def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 m=json.loads((a.native/'manifest.json').read_text());assert m['complete'] and m['fps']==30
 rows=[json.loads(s) for s in (a.native/'index.jsonl').read_text().splitlines()];assert len({r['id'] for r in rows})==len(rows)
 a.output.mkdir(parents=True,exist_ok=False);total=sum(r['frames'] for r in rows)
 arrays={k:np.lib.format.open_memmap(a.output/f'{k}.npy',mode='w+',dtype='float32',shape=(total,d)) for k,d in [('native',38),('feature',68),('contact',2)]}
 sums=np.zeros(68,np.float64);squares=sums.copy();count=offset=0;began=time.time()
 for i,r in enumerate(rows):
  n=np.load(a.native/'motions'/(r['id']+'.npy'));f,_=encode(n);c=np.load(a.native/'contacts'/(r['id']+'.npy'))
  assert len(n)==r['frames'] and np.isfinite(f).all();end=offset+len(n);r['offset']=offset
  for k,v in [('native',n),('feature',f),('contact',c)]:arrays[k][offset:end]=v
  if r['split']=='train':sums+=f.sum(0,dtype=np.float64);squares+=np.square(f.astype(np.float64)).sum(0);count+=len(f)
  offset=end
  if i%5000==0:print(f'packed {i}/{len(rows)} elapsed={time.time()-began:.1f}s',flush=True)
 for v in arrays.values():v.flush()
 mean=sums/count;std=np.sqrt(np.maximum(squares/count-mean**2,0)).clip(1e-4)
 np.save(a.output/'mean.npy',mean.astype('float32'));np.save(a.output/'std.npy',std.astype('float32'));write_json(a.output/'rows.json',rows)
 write_json(a.output/'manifest.json',dict(complete=True,fps=30,kind='rot68_all',native_root=str(a.native.resolve()),native_manifest_sha256=sha256(a.native/'manifest.json'),frames=total,clips=len(rows),train_stat_frames=count,normalization='train frames only, std floor1e-4',array_sha256={k:sha256(a.output/f'{k}.npy') for k in [*arrays,'mean','std']},rows_sha256=sha256(a.output/'rows.json')))
if __name__=='__main__':main()
