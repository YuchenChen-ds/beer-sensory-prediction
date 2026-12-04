"""Three-problem CPU submission entry point. No external service or API is needed."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

CODE=Path(__file__).resolve().parent
ROOT=CODE.parent

def command(script, arguments, log):
    log.parent.mkdir(parents=True,exist_ok=True)
    argv=[sys.executable,'-B','-X','faulthandler','-u',str(CODE/script),*map(str,arguments)]
    env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONMALLOC='malloc')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[k]='1'
    with log.open('w',encoding='utf-8') as h:
        h.write(json.dumps(argv,ensure_ascii=False)+'\n');h.flush()
        for attempt in range(1,4):
            p=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                               encoding='utf-8',errors='replace',env=env)
            for line in p.stdout:
                print(line,end='',flush=True);h.write(line);h.flush()
            rc=p.wait()
            if rc not in (-1073741819,3221225477) or attempt==3:break
            message=f'{script}: Windows native access violation; fresh-process retry {attempt}/2\n'
            print(message,end='',flush=True);h.write(message);h.flush()
    if rc: raise RuntimeError(f'{script} exited {rc}. See {log}')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task',choices=['all','q1','q2','q3'],default='all')
    ap.add_argument('--mode',choices=['reproduce','train','predict','generate'],default=None)
    ap.add_argument('--data-dir',type=Path,default=ROOT/'data')
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--input',type=Path,help='Unlabelled chemistry CSV for Q1 inference')
    ap.add_argument('--model',type=Path)
    ap.add_argument('--q2-result',type=Path)
    ap.add_argument('--state-dir',type=Path,help='Q3 state directory containing final/, for generate mode')
    ap.add_argument('--overwrite',action='store_true',help='Explicitly permit writing into a nonempty output directory')
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--bootstrap',type=int,default=500)
    ap.add_argument('--compare-q3',action='store_true',help='Rerun 7 generators and 5 transfer strategies before final outputs')
    ap.add_argument('--style',default='Tripel')
    ap.add_argument('--n',type=int,default=50)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    mode=args.mode or ('predict' if args.input else 'reproduce')
    if args.jobs<1 or args.bootstrap<1:ap.error('jobs and bootstrap must be positive')
    if (mode=='predict')!=bool(args.input):ap.error('Only predict mode accepts and requires --input')
    if args.q2_result and mode!='predict':ap.error('--q2-result is only for predict')
    if args.model and mode not in ['predict','generate']:ap.error('--model is for predict or generate')
    if args.state_dir and mode!='generate':ap.error('--state-dir is only for generate')
    if args.compare_q3 and mode!='reproduce':ap.error('--compare-q3 requires reproduce mode')
    if mode in ['predict','train'] and args.task=='q3':ap.error('Q3 supports reproduce or generate')
    suffix={'predict':'新数据预测','generate':'新风格生成'}.get(mode,'')
    out=(args.output_dir or ROOT/'结果'/suffix).resolve()
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        ap.error(f'Output directory is nonempty: {out}. Use a new --output-dir or explicit --overwrite.')
    if out==CODE or CODE in out.parents:ap.error('Output must be outside the code directory')
    data=args.data_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    if mode in ['predict','train']:
        task=args.task if args.task!='all' else 'all'
        cli=['--mode',mode,'--task',task,'--data-dir',data,'--output-dir',out,
             '--jobs',args.jobs,'--bootstrap',args.bootstrap]
        for opt,value in [('--input',args.input),('--model',args.model),('--q2-result',args.q2_result)]:
            if value is not None:cli.extend([opt,value.resolve()])
        command('q12_runner.py',cli,out/'日志'/'q12.log')
    elif mode=='generate':
        if args.task not in ['all','q3']:ap.error('generate is for Q3')
        model=(args.model or ROOT/'结果'/'q1'/'problem1_final_model.pkl').resolve()
        state=(args.state_dir or ROOT/'结果'/'q3').resolve()
        q3out=out/'q3'
        command('problem3.py',['--stage','generate','--data',data,'--output',q3out,
            '--state-dir',state,'--q1-model',model,'--style',args.style,'--n',args.n,'--seed',args.seed],out/'日志'/'q3_generate.log')
    else:
        if args.task in ['all','q1','q2']:
            command('q12_runner.py',['--task',args.task,'--data-dir',data,'--output-dir',out,
                '--jobs',args.jobs,'--bootstrap',args.bootstrap],out/'日志'/'q12.log')
        if args.task in ['all','q3']:
            model=out/'q1'/'problem1_final_model.pkl'
            if not model.exists():
                command('q12_runner.py',['--mode','train','--task','q1','--data-dir',data,
                    '--output-dir',out,'--jobs',args.jobs],out/'日志'/'q1_for_q3.log')
            q3out=out/'q3';q3out.mkdir(parents=True,exist_ok=True)
            if args.compare_q3:
                command('problem3.py',['--stage','compare','--data',data,'--output',q3out,
                    '--q1-code',CODE,'--q1-model',model],out/'日志'/'q3_compare.log')
            else:
                # Fixed before this reproduction; no selection from new results.
                selection=dict(generator='pooled_gaussian_k30',transfer='strict_multistart_grade_guard',
                    status='fixed from prior development comparison; Gaussian baseline retained for official generation')
                (q3out/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
            command('problem3.py',['--stage','final','--data',data,'--output',q3out,
                '--q1-code',CODE,'--q1-model',model],out/'日志'/'q3_final.log')
        if args.task=='all':
            command('sanity_check.py',['--results',out,'--data-dir',data],out/'日志'/'verify_q12.log')
            command('constraint_audit.py',['--results',out,'--data-dir',data],out/'日志'/'verify_all.log')
        if args.task in ['all','q2']:
            command('audit_inputs.py',['--results',out,'--data-dir',data],out/'日志'/'audit_inputs.log')
    command('export_results.py',['--results',out,'--data-dir',data],out/'日志'/'export_results.log')
    manifest=dict(mode=mode,task=args.task,seconds=time.monotonic()-started,
        data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(data.glob('*')) if p.is_file()},
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CODE.glob('*.py'))},
        comparison_policy='Q1/Q2 historical completed comparisons retained; Q3 optional --compare-q3',
        outputs=str(out),grade_meaning='relative quantile grades, not original absolute intensity')
    (out/'运行记录.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Completed: {out}',flush=True)

if __name__=='__main__':main()
