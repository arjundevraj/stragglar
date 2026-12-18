#!/usr/bin/env python3
"""Validate a completed suite, export paper-schema CSVs, and plot measured data."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[2]; run=a.run.resolve()
if not (run/'COMPLETE').exists(): raise SystemExit('Refusing an incomplete suite')
converter=root/'paper_data/scripts/lazy_to_scaling_csv.py'
fixed_rows=list(csv.DictReader((run/'scaling_with_delay/raw.csv').open())) if (run/'scaling_with_delay/raw.csv').exists() else []
fixed_delay=fixed_rows[0]['delay_ms'] if fixed_rows else '10.68'
for name,delay in [('scaling','-1'),('scaling_with_delay',fixed_delay)]:
 if (run/name/'raw.csv').exists():
  with (run/f'8gpu_{name}.csv').open('w') as out:
   subprocess.run([sys.executable,str(converter),str(run/name/'raw.csv'),delay],stdout=out,check=True)
delay_tags=[tag for tag in ['1GiB','4GiB'] if any(run.glob(f'delay_{tag}_d*'))]
if len(delay_tags)>1: raise SystemExit('Mixed delay sweep sizes in one suite')
delay_tag=delay_tags[0] if delay_tags else '1GiB'
delay_dirs=sorted(run.glob(f'delay_{delay_tag}_d*'),key=lambda f:int(f.name.split('_d')[-1]))
if delay_dirs:
 with (run/f'8gpu_delay_{delay_tag}.csv').open('w') as out:
  out.write('algorithm,buffer_size_bytes,iteration,delay,runtime_ms,bw_gbs\n')
  out.flush()
  for d in delay_dirs:
   subprocess.run([sys.executable,str(converter),str(d/'raw.csv'),d.name.split('_d')[-1],'--total','--no-header'],stdout=out,check=True)
rows=[]
for folder in sorted(run.iterdir()):
 if not (folder/'raw.csv').exists(): continue
 if not (folder/'COMPLETE').exists(): raise RuntimeError('Incomplete case')
 for r in csv.DictReader((folder/'raw.csv').open()):
  if r['verified']!='1': raise RuntimeError('Unverified row')
  rows.append(dict(r,case=folder.name))
groups=defaultdict(list)
for r in rows: groups[r['case'],r['algorithm'],int(r['req_bytes'])].append(r)
with (run/'summary.csv').open('w') as out:
 w=csv.writer(out); w.writerow(['case','algorithm','bytes','samples','median_exposed_ms','median_total_ms','min_exposed_ms','max_exposed_ms'])
 for (case,alg,n),rs in sorted(groups.items()):
  times=[float(r['exposed_ms']) for r in rs]
  w.writerow([case,alg,n,len(rs),statistics.median(times),statistics.median(float(r['total_ms']) for r in rs),min(times),max(times)])
# Plot Fig. 14's three panels once every panel is available.
exports=['8gpu_scaling.csv','8gpu_scaling_with_delay.csv',f'8gpu_delay_{delay_tag}.csv']
if all((run/name).exists() for name in exports):
 config=run/'config.txt'
 values={}
 if config.exists():
  values=dict(line.split('=',1) for line in config.read_text().splitlines() if '=' in line)
 values.update(world_size='8',node_count='4',ranks_per_node='2',delay_tag=delay_tag,
               remote_transport='PortChannel/MSCCL++-RDMA',
               local_transport='pinned-shared-host-memory',prework='custom')
 config.write_text(''.join(f'{key}={value}\n' for key,value in values.items()))
 subprocess.run([sys.executable,str(root/'paper_data/scripts/ar_benchmark_plots.py'),
                 str(run),str(run/'combined_8gpu_results_multinode.pdf')],check=True)
 print(f'{len(rows)} validated measurements; wrote CSVs and the plot to {run}')
else:
 print(f'{len(rows)} validated measurements; wrote CSVs to {run}; three-panel plot requires scaling and delay results')
