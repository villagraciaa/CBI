#!/usr/bin/env python3
"""Explicit opt-in, per-target timeouts, per-rank receipts. No automatic certification.
Run from developer source tree with mpi4py/CuPy installed as required.
Plan is conservative and not a complete backend audit; a skipped target is never PASS.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,signal,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1]
FLAGS=('CBI_STAGE71_MPI_TEST','CBI_TEST_MPI','CBI_MPI_OWNER_TEST','CBI_TEST_GPU','CBI_TEST_CUDA')

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def discover():
    env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    for flag in FLAGS:env.pop(flag,None)
    files=sorted((ROOT/'tests_dev').glob('test_stage71*.py'))
    out=subprocess.run([sys.executable,'-m','pytest','--collect-only','-q','-p','no:cacheprovider',*[str(p.relative_to(ROOT)) for p in files]],cwd=ROOT,env=env,capture_output=True,text=True,timeout=60,check=True).stdout
    source=hashlib.sha256()
    for path in sorted(list((ROOT/'certified_intervals').rglob('*'))+list((ROOT/'tests_dev').rglob('*.py'))+[Path(__file__).resolve(),ROOT/'tools/hardware_receipts_dev.py']):
        if path.is_file() and path.suffix in ('.py','.json','.cu','.cpp') and '__pycache__' not in path.parts:
            source.update(path.relative_to(ROOT).as_posix().encode()+b'\0'+bytes.fromhex(digest(path)))
    identity=source.hexdigest()
    plan=[]
    for node in out.splitlines():
        if not re.match(r'^tests_dev/test_stage71\S+\.py::test_',node):continue
        file,fn=node.split('::',1);src=(ROOT/file).read_text();name=fn.split('[')[0];param=fn[len(name):]
        gpu=('[gpu' in param or name.startswith(('test_real_gpu','test_gpu')) and name!='test_gpu_knapsack_admission' or 'test_stage71rb_gpu_graph_bitset' in file)
        mpi=('_mpi' in name and name.startswith('test_'))
        param_mpi=('CBI_TEST_MPI' in src and ('[cpu' in param or '[gpu' in param))
        modes=[]
        if gpu:modes.append('gpu')
        if mpi or (param_mpi and '[cpu' in param):modes.append('mpi')
        if gpu and param_mpi:modes.append('hybrid')
        # Explicit real-MPI tests with an actual CUDA switch in their own function.
        if mpi:
            match=re.search(r'^def '+re.escape(name)+r'\([^\n]*\):[^\n]*\n(.*?)(?=^def |^@|\Z)',src,re.M|re.S)
            if match and 'CBI_TEST_CUDA' in match.group(1) and ('gpu' in match.group(1)):modes.append('hybrid')
        for mode in modes:plan.append({'nodeid':node,'mode':mode,'test_sha256':digest(ROOT/file),'source_sha256':identity})
    return plan

def classify(directory,entry,ranks,nonce,returncode,timedout=False):
    if timedout:return 'TIMEOUT'
    if returncode!=0:return 'FAIL'
    seen=[]
    for r in range(ranks):
        p=directory/f'rank_{r}.json'
        try:a=json.loads(p.read_text())
        except (OSError,ValueError):return 'MISSING_RECEIPT'
        if (a.get('rank'),a.get('size'),a.get('mode'),a.get('nonce'),a.get('exitstatus'))!=(r,ranks,entry['mode'],nonce,0):return 'INVALID_RECEIPT'
        if entry['mode'] in ('gpu','hybrid') and not a.get('gpu'):return 'INVALID_RECEIPT'
        reports=a.get('reports',[])
        if any(q.get('nodeid')!=entry['nodeid'] for q in reports):return 'INVALID_RECEIPT'
        if any(q.get('outcome')=='failed' for q in reports):return 'FAIL'
        if any(q.get('outcome')=='skipped' for q in reports):seen.append('SKIP');continue
        if sorted((q.get('phase'),q.get('outcome')) for q in reports)!=[('call','passed'),('setup','passed'),('teardown','passed')]:return 'INVALID_RECEIPT'
        seen.append('PASS')
    return 'PASS' if all(s=='PASS' for s in seen) else 'SKIP'

def run_target(entry,directory,ranks,launcher,timeout):
    directory.mkdir(parents=True,exist_ok=False);mode=entry['mode'];world=1 if mode=='gpu' else ranks;nonce=uuid.uuid4().hex
    env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CBI_RECEIPT_DIR=str(directory),CBI_RECEIPT_RANKS=str(world),CBI_RECEIPT_MODE=mode,CBI_RECEIPT_NONCE=nonce)
    for flag in FLAGS:env.pop(flag,None)
    if mode!='gpu':
        for flag in FLAGS[:3]:env[flag]='1'
    if mode!='mpi':
        for flag in FLAGS[3:]:env[flag]='1'
    cmd=[sys.executable,'-m','pytest','-q','-p','no:cacheprovider','-p','tools.hardware_receipts_dev',entry['nodeid']]
    if world>1:cmd=[launcher,'-n',str(world),*cmd]
    start=time.monotonic();timedout=False
    with (directory/'test.log').open('wb') as log:
        try:
            p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:rc=p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timedout=True
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                rc=p.wait()
        except OSError as e:log.write(str(e).encode());rc=-1
    result=dict(entry,status=classify(directory,entry,world,nonce,rc,timedout),ranks=world,seconds=time.monotonic()-start,returncode=rc,command=cmd,nonce=nonce)
    tmp=directory/'result.tmp';tmp.write_text(json.dumps(result,indent=2));os.replace(tmp,directory/'result.json');return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['mpi','gpu','hybrid','all'],default='all');p.add_argument('--output',type=Path,required=True);p.add_argument('--run',action='store_true');p.add_argument('--ranks',type=int,default=2);p.add_argument('--launcher',default='mpirun');p.add_argument('--timeout',type=int,default=180);p.add_argument('--start-index',type=int,default=0);p.add_argument('--limit',type=int,default=10000);a=p.parse_args()
    if not 2<=a.ranks<=64 or not 1<=a.timeout<=86400 or a.start_index<0 or a.limit<1:p.error('invalid rank/time/index limits')
    plan=[e for e in discover() if a.mode=='all' or e['mode']==a.mode];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    planfile=out/'plan.json';payload=json.dumps(plan,indent=2)
    if planfile.exists() and planfile.read_text()!=payload:p.error('existing plan differs; use a new output directory')
    tmp=planfile.with_suffix('.tmp');tmp.write_text(payload);os.replace(tmp,planfile);print(f'{len(plan)} plan targets',flush=True)
    if not a.run:return 0
    statuses=[]
    for i in range(a.start_index,min(len(plan),a.start_index+a.limit)):
        # Unique attempt paths retain previous results instead of overwriting them.
        r=run_target(plan[i],out/f'{i:04d}_{uuid.uuid4().hex[:10]}',a.ranks,a.launcher,a.timeout);statuses.append(r['status']);print(i,r['status'],r['nodeid'],flush=True)
    return 0 if statuses and all(s=='PASS' for s in statuses) else 1
if __name__=='__main__':raise SystemExit(main())
