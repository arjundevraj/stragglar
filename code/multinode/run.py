#!/usr/bin/env python3
"""Launch the 8-rank multi-node benchmark over SSH and collect its outputs."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
# The four 2-GPU hosts, in rank order (ranks 2h, 2h+1 run on host h), and the address of host 0 for the
# MSCCL++ bootstrap. Site-specific: set them for your cluster.
HOSTS=[h for h in os.environ.get('MULTINODE_HOSTS','').split(',') if h]
BOOTSTRAP=os.environ.get('MULTINODE_BOOTSTRAP_ADDR','')   # e.g. <host0 IP>
EXTRA_LD=os.environ.get('MULTINODE_EXTRA_LD_LIBRARY_PATH','')   # e.g. the pip nvidia-*/lib dir of a CUDA 13 venv
IFNAME=os.environ.get('MSCCLPP_SOCKET_IFNAME','eno8303')
SIZES='262144,1048576,4194304,16777216,67108864,268435456,1073741824,2147483648,3221225472,4294967296'
def ssh(host,command,**kw):
 return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',host,shlex.join(map(str,command))],**kw)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def git(cwd,*args):

 r=subprocess.run(['git',*args],cwd=cwd,text=True,capture_output=True)
 return r.stdout.strip() if r.returncode==0 else ''
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--phase',choices=['smoke','scaling','delay','all','single'],default='smoke')
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--preflight',type=Path,help='Optional testbed script, run on each host before and after, that prints its NIC counters as JSON; '
                'with it, the run also checks that every active NIC carried traffic')
 p.add_argument('--mscclpp',type=Path,default=Path(os.environ.get('MSCCLPP_ROOT','')),help='MSCCL++ checkout (default $MSCCLPP_ROOT)')
 p.add_argument('--sizes',default=SIZES)
 p.add_argument('--algs',default='stragglar,ring,rhd,direct,allpairs')
 p.add_argument('--delay',default='10.68')
 p.add_argument('--sweep-delays',default=','.join(map(str,range(0,51,5))),help='Comma-separated integer delays in ms, executed in the given order')
 p.add_argument('--iterations',type=int,default=50)
 p.add_argument('--channels',type=int,default=4)
 p.add_argument('--slice-bytes',type=int,default=0)
 p.add_argument('--port',type=int,default=36750)
 p.add_argument('--timeout',type=int,default=1800)
 p.add_argument('--calibration-from',type=Path,help='Completed scaling/raw.csv supplying identical ideal delays')
 a=p.parse_args()
 try: sweep_delays=[int(d) for d in a.sweep_delays.split(',')]
 except ValueError: p.error('--sweep-delays requires comma-separated integers')
 if not sweep_delays or len(set(sweep_delays))!=len(sweep_delays) or any(d<0 or d>60000 for d in sweep_delays):
  p.error('--sweep-delays must contain unique values between 0 and 60000 ms')
 calibrated={}
 if a.calibration_from:
  if not (a.calibration_from.parent/'COMPLETE').exists(): p.error('Calibration case is incomplete')
  for row in csv.DictReader(a.calibration_from.open()):
   n=int(row['req_bytes']); value=float(row['ideal_delay_ms'])
   if row['verified']!='1' or value<=0: p.error('Calibration rows must be verified ideal measurements')
   if n in calibrated and calibrated[n]!=value: p.error('Conflicting calibrated delays')
   calibrated[n]=value
 if not set(a.algs.split(',')) <= {'stragglar','ring','rhd','direct','allpairs'}: p.error('Only native algorithms are supported')
 out=a.output.resolve(); out.mkdir(parents=True,exist_ok=False)
 binary=ROOT/'code/multinode/build/multinode_bench'; library=(a.mscclpp/'build/lib/libmscclpp.so').resolve()
 deps=subprocess.check_output(['ldd',str(binary)],text=True)
 (out/'ldd.txt').write_text(deps)
 if 'nccl' in deps.lower(): raise RuntimeError('NCCL dependency found')
 script=a.preflight.read_text() if a.preflight else None
 def preflight(item):
  i,h=item
  r=ssh(h,['python3','-',i,2,'--transport','direct','--local-proxy'],input=script,text=True,capture_output=True,timeout=45)
  (out/f'preflight_node{i}.json').write_text(r.stdout)
  (out/f'preflight_node{i}.stderr').write_text(r.stderr)
  if r.returncode: raise RuntimeError(f'Preflight failed on {h}')
  return json.loads(r.stdout)
 before=None
 if script:
  with concurrent.futures.ThreadPoolExecutor() as pool: before=list(pool.map(preflight,enumerate(HOSTS)))
 remote='/tmp/stragglar-multinode-'+out.name
 def deploy(h):
  ssh(h,['mkdir','-p',remote],check=True)
  subprocess.run(['scp','-q',str(binary),f'{h}:{remote}/multinode_bench'],check=True)
  subprocess.run(['scp','-q',str(library),f'{h}:{remote}/libmscclpp.so.0'],check=True)
 with concurrent.futures.ThreadPoolExecutor() as pool: list(pool.map(deploy,HOSTS))
 manifest={'created':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'hosts':HOSTS,'gpus':8,'ranks_per_host':2,
   'backend':'native MSCCL++','network':'GPUDirect RDMA over a full host mesh','local':'GPU copies through pinned shared host memory',
   'nccl':False,'dtype':'fp32','straggler_rank':7,'nic_by_host_pair':[[-1,0,2,1],[0,-1,1,2],[2,1,-1,0],[1,2,0,-1]],
   'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
   'binary_sha256':sha(binary),'library_sha256':sha(library),
   'source_revision':git(ROOT,'rev-parse','HEAD'),
   'mscclpp_revision':git(a.mscclpp,'rev-parse','HEAD'),
   'cuda':subprocess.check_output(['nvcc','--version'],text=True),
   'preflight':before,'sources':{str(f.relative_to(ROOT)):sha(f) for f in [*sorted((ROOT/'code/multinode').glob('*.cu')),*sorted((ROOT/'code/multinode').glob('*.hpp')),ROOT/'code/mscclpp/kernels.cuh',ROOT/'code/mscclpp/schedules.hpp',ROOT/'code/lazy/schedules.h',ROOT/'code/lazy/lazy_kernels.cuh']}}
 if a.calibration_from:
  manifest['calibration_source_sha256']=sha(a.calibration_from)
  manifest['reused_ideal_delays_ms']=calibrated
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 (out/'mscclpp-local.patch').write_text(git(a.mscclpp,'diff','HEAD'))
 (out/'repository.patch').write_text(git(ROOT,'diff','HEAD'))
 (out/'source').mkdir()
 for f in [ROOT/'code/mscclpp/kernels.cuh',ROOT/'code/mscclpp/schedules.hpp',ROOT/'code/lazy/schedules.h',ROOT/'code/lazy/lazy_kernels.cuh']:
  target=out/'source'/f.relative_to(ROOT); target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(f.read_bytes())
 for f in (ROOT/'code/multinode').iterdir():
  if f.is_file():
   target=out/'source'/f.relative_to(ROOT); target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(f.read_bytes())
 def run(name,sizes,delay,iters,algs=None):
  algs=a.algs if algs is None else algs
  print(f'RUN {name}: sizes={sizes} delay={delay} iterations={iters}',flush=True)
  work=out/name; work.mkdir()
  def rank(r):
   h=HOSTS[r//2]
   env=[f'LD_LIBRARY_PATH={remote}:/usr/local/cuda/lib64:{EXTRA_LD}',f'MSCCLPP_SOCKET_IFNAME={IFNAME}','MSCCLPP_IB_GID_INDEX=3',
     'MSCCLPP_LOG_LEVEL=WARN','CUDA_MODULE_LOADING=EAGER',f'SLURM_PROCID={r}',f'SLURM_LOCALID={r%2}',
     'SLURM_JOB_NUM_NODES=4','SLURM_NTASKS=8',f'SLURM_NODEID={r//2}',f'MSCCLPP_BOOTSTRAP_ADDR={BOOTSTRAP}:{a.port}',
     f'AR_IDEAL_MARGIN_MS={os.environ.get("AR_IDEAL_MARGIN_MS","2")}']
   command=['timeout','--signal=TERM','--kill-after=5s',str(a.timeout),'env',*env,f'{remote}/multinode_bench',
       '--algs',algs,'--sizes',sizes,'--delay',delay,'--iters',str(iters),'--warmup','2','--channels',str(a.channels),
       '--slice-bytes',str(a.slice_bytes),'--out',f'{remote}/{name}.csv']
   if delay=='ideal' and calibrated:
    command += ['--ideal-delays',','.join(str(calibrated[int(n)]) for n in sizes.split(','))]
   (work/f'rank{r}.command.json').write_text(json.dumps(command,indent=2)+'\n')
   with (work/f'rank{r}.log').open('w') as f:
    try: rc=ssh(h,command,stdout=f,stderr=subprocess.STDOUT,timeout=a.timeout+15).returncode
    except subprocess.TimeoutExpired: rc=124
   (work/f'rank{r}.status').write_text(str(rc)+'\n')
   return rc==0 and f'CORRECTNESS_PASS rank={r}' in (work/f'rank{r}.log').read_text()
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: passed=list(pool.map(rank,range(8)))
  subprocess.run(['scp','-q',f'{HOSTS[3]}:{remote}/{name}.csv',str(work/'raw.csv')],check=False)
  if not all(passed): raise RuntimeError(f'{name} failed: {passed}')
  rows=list(csv.DictReader((work/'raw.csv').open()))
  expected={(alg,int(n),i) for alg in algs.split(',') for n in sizes.split(',') for i in range(iters)}
  actual={(r['algorithm'],int(r['req_bytes']),int(r['iter'])) for r in rows}
  if actual!=expected or len(rows)!=len(expected) or any(r['verified']!='1' for r in rows): raise RuntimeError('CSV validation failed')
  (work/'COMPLETE').write_text('All eight ranks and all requested CSV rows passed\n')
  print(f'PASS {name}: {len(rows)} measurements',flush=True)
 if a.phase=='smoke':
  run('small','28,1048580,16777216','0',3)
  run('delayed','1048580,16777216','5',3)
  run('ideal','1048580','ideal',3)
  run('large','4294967296','5',1)
 if a.phase=='single': run('single',a.sizes,a.delay,a.iterations)
 if a.phase in ['scaling','all']:
  run('scaling',a.sizes,'ideal',a.iterations)
  run('scaling_with_delay',a.sizes,a.delay,a.iterations)
 if a.phase in ['delay','all']:
  delay_algs=','.join(alg for alg in a.algs.split(',') if alg!='direct')
  if not delay_algs: raise RuntimeError('Delay sweep requires an algorithm other than Broadcast')
  for d in sweep_delays: run(f'delay_1GiB_d{d}','1073741824',str(d),a.iterations,delay_algs)
 def counters(item):
  i,h=item
  r=ssh(h,['python3','-',i,2,'--transport','direct','--local-proxy'],input=script,text=True,capture_output=True,timeout=45)
  (out/f'postflight_node{i}.json').write_text(r.stdout)
  if r.returncode: raise RuntimeError(f'Postflight failed on {h}')
  after=json.loads(r.stdout)
  return [{k:after['nics'][n]['counters_4byte_units'][k]-before[i]['nics'][n]['counters_4byte_units'][k] for k in ['port_xmit_data','port_rcv_data']} for n in range(4)]
 if script:
  with concurrent.futures.ThreadPoolExecutor() as pool: deltas=list(pool.map(counters,enumerate(HOSTS)))
  (out/'nic_counter_deltas.json').write_text(json.dumps(deltas,indent=2)+'\n')
  for i,node in enumerate(deltas):
   if any(node[n][k]<=0 for n in range(3) for k in ['port_xmit_data','port_rcv_data']):
    raise RuntimeError(f'No bidirectional traffic on an active NIC on host {i}')
 (out/'COMPLETE').write_text('PASS\n')
 print(f'COMPLETE {out}',flush=True)
if __name__=='__main__': main()
