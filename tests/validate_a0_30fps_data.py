#!/usr/bin/env python3
"""Audit the new FPS dataset before any formal training is allowed."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from g1.fps30.data import Data30
from g1.reconstruction_study.representation import decode
from g1.data import split_for_group
from g1.common import sha256,write_json,read_g1_csv,csv_values_to_model_features,canonicalize
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);a=p.parse_args();d=Data30(a.data);native=Path(d.manifest['native_root']);nm=json.loads((native/'manifest.json').read_text())
assert nm['fps']==30 and nm['source_fps']==120 and nm['source_count']==142220 and not nm['smoke']
assert abs(nm['contact_displacement_squared_m2']-.002*(20/30)**2)<1e-12
assert sha256(native/'manifest.json')==d.manifest['native_manifest_sha256']
assert len(d.rows)==len(d.by_id)==d.manifest['clips'];assert sum(r['frames'] for r in d.rows)==d.manifest['frames']
splits={k:[r for r in d.rows if r['split']==k] for k in ['train','val','test']};groups={k:{r['source_group'] for r in v} for k,v in splits.items()}
assert all(splits.values()) and not (groups['train']&groups['test'] or groups['train']&groups['val'] or groups['val']&groups['test'])
for r in d.rows:assert split_for_group(r['source_group'],3407)==r['split'] and 60<=r['frames']<=294
for k,arr in d.arrays.items():
 assert sha256(a.data/f'{k}.npy')==d.manifest['array_sha256'][k]
 for offset in range(0,len(arr),100000):assert np.isfinite(arr[offset:offset+100000]).all()
sums=np.zeros(68,np.float64);sq=sums.copy();count=0
for r in splits['train']:
 x=d.arrays['feature'][r['offset']:r['offset']+r['frames']].astype(np.float64);sums+=x.sum(0);sq+=(x*x).sum(0);count+=len(x)
np.testing.assert_allclose(sums/count,d.mean,rtol=1e-5,atol=1e-6);np.testing.assert_allclose(np.sqrt(np.maximum(sq/count-(sums/count)**2,0)).clip(1e-4),d.std,rtol=1e-5,atol=1e-6)
maxerr=0.;chosen=np.linspace(0,len(d.rows)-1,200,dtype=int)
for i in chosen:
 b=d.batch([d.rows[i]]);err=float((decode(b['feature'],b['anchor'])-b['native']).abs().max());maxerr=max(maxerr,err);assert err<1e-4
for i in chosen[::10]:
 r=d.rows[i];raw=csv_values_to_model_features(read_g1_csv(Path(nm['source_root'])/r['source']));ref=canonicalize(raw[::4][r['start_frame']:r['start_frame']+r['frames']]);n=d.arrays['native'][r['offset']:r['offset']+len(ref)];np.testing.assert_allclose(ref[:,:9],n[:,:9],atol=1e-4,rtol=1e-5)
write_json(a.data/'validation.json',dict(complete=True,fps=30,manifest_sha256=sha256(a.data/'manifest.json'),split_counts={k:len(v) for k,v in splits.items()},source_groups_disjoint=True,train_only_statistics=True,finite_arrays=True,roundtrip_samples=len(chosen),roundtrip_max_abs=maxerr,raw120_to30_root_pose_samples=len(chosen[::10])))
print('30 FPS dataset audit PASSED',flush=True)
