"""Regenerate figures in one process by default; all paths relative to this file."""
from pathlib import Path
import os,sys,json,subprocess,time,argparse,platform,tempfile,importlib,traceback
from datetime import datetime
from catalog import FIGURES

ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--only',nargs='+',help='Figure number(s), e.g. 6 17, or full stem(s).')
    ap.add_argument('--isolate',action='store_true',help='Use a separate process per figure (optional host diagnostic).')
    args=ap.parse_args();selected=FIGURES
    if args.only:
        desired={str(x) for x in args.only}
        selected=[r for i,r in enumerate(FIGURES,1) if str(i) in desired or r[0] in desired]
        if len(selected)!=len(desired):ap.error('Unknown or duplicated figure selection')
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',MPLBACKEND='Agg',PYTHONMALLOC='malloc')
    os.environ.update({k:env[k] for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONUTF8','MPLBACKEND']})
    results=[];start=time.perf_counter()
    def checkpoint(current=None):
        report={'timestamp':datetime.now().astimezone().isoformat(),'python':sys.version,'executable':sys.executable,'mode':'isolated' if args.isolate else 'single_process','platform':platform.platform(),'total_seconds':round(time.perf_counter()-start,3),'requested':len(selected),'completed':sum(r['returncode']==0 for r in results),'current':current,'results':results}
        (ROOT/'运行记录.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        return report
    checkpoint()
    for stem,module,func,title,problem in selected:
        entry=ROOT/(stem+'.py');t=time.perf_counter()
        checkpoint(stem)
        if not args.isolate:
            try:
                getattr(importlib.import_module(module),func)()
                results.append({'stem':stem,'returncode':0,'seconds':round(time.perf_counter()-t,3)})
            except Exception:
                error=traceback.format_exc();print(error,flush=True)
                results.append({'stem':stem,'returncode':1,'seconds':round(time.perf_counter()-t,3),'error':error})
                checkpoint()
                break
            checkpoint()
            continue
        attempts=[]
        for attempt in range(1,5):
            # A fresh cache namespace also avoids stale/corrupt host .pyc files.
            with tempfile.TemporaryDirectory(prefix='mathorcup-plot-cache-') as cache:
                p=subprocess.run([sys.executable,'-B','-X','pycache_prefix='+cache,'-X','utf8','-X','faulthandler','-u',str(entry)],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
            attempts.append({'attempt':attempt,'returncode':p.returncode,'output':p.stdout})
            print(p.stdout,end='',flush=True)
            # This host intermittently terminates native plotting processes.
            # Retry only Windows access violations; never retry Python/data errors.
            if p.returncode not in (-1073741819,3221225477):break
            if attempt<4:print(f'{stem}: Windows native access violation; fresh-process retry {attempt}/3',flush=True)
        results.append({'stem':stem,'returncode':p.returncode,'seconds':round(time.perf_counter()-t,3),'attempts':attempts})
        checkpoint()
        if p.returncode:break
    report=checkpoint()
    if report['completed']!=len(selected):raise SystemExit(1)
    from input_manifest import capture
    capture()
    from verify_bundle import verify
    verify()

if __name__=='__main__': main()
