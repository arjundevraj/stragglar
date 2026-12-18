#!/usr/bin/env python3
"""Combine disjoint algorithms from completed suites, retaining source provenance."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('runs',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
parents=[r.resolve() for r in a.runs]
for r in parents:
 if not (r/'COMPLETE').exists(): raise SystemExit(f'Incomplete source suite: {r}')
metadata=[json.loads((r/'manifest.json').read_text()) for r in parents]
for key in ['hosts','gpus','ranks_per_host','network','local','library_sha256','dtype','straggler_rank']:
 if any(m[key]!=metadata[0][key] for m in metadata): raise SystemExit(f'Incompatible {key}')
for key in ['iterations','channels','slice_bytes','sizes','delay']:
 if any(m['args'][key]!=metadata[0]['args'][key] for m in metadata): raise SystemExit(f'Incompatible {key}')
for key in ['code/multinode/transport.hpp','code/multinode/local_staging.hpp','code/mscclpp/kernels.cuh']:
 if any(m['sources'][key]!=metadata[0]['sources'][key] for m in metadata): raise SystemExit(f'Incompatible executor {key}')
cases=[{d.name for d in r.iterdir() if (d/'raw.csv').exists()} for r in parents]
if any(c!=cases[0] for c in cases): raise SystemExit('Source cases differ')
output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
manifest={'sources':[{'path':str(r),'manifest_sha256':hashlib.sha256((r/'manifest.json').read_bytes()).hexdigest(),
                     'binary_sha256':m['binary_sha256'],'algorithms':m['args']['algs']} for r,m in zip(parents,metadata)],
          'note':'Separate sequential suites; identical executor/transport sources and reused ideal delays. See source rank logs.'}
(output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
for case in sorted(cases[0]):
 rows=[];header=None;seen=set();ideal={}
 for root in parents:
  if not (root/case/'COMPLETE').exists(): raise SystemExit(f'Incomplete case {case}')
  with (root/case/'raw.csv').open() as f:
   reader=csv.DictReader(f)
   if header is None: header=reader.fieldnames
   if reader.fieldnames!=header: raise SystemExit('CSV headers differ')
   for row in reader:
    key=(row['algorithm'],row['req_bytes'],row['iter'])
    if key in seen or row['verified']!='1': raise SystemExit('Duplicate or unverified measurement')
    seen.add(key)
    if case=='scaling':
     n=row['req_bytes'];delay=row['ideal_delay_ms']
     if n in ideal and float(ideal[n])!=float(delay): raise SystemExit('Ideal delays differ')
     ideal[n]=delay
    rows.append(row)
 target=output/case;target.mkdir()
 with (target/'raw.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=header);w.writeheader();w.writerows(rows)
 (target/'COMPLETE').write_text('Imported verified measurements from completed source suites\n')
(output/'COMPLETE').write_text('All source suites and merged CSV records passed\n')
print(output)
