"""Portable orchestration: final solutions, method comparisons and 22 figures."""
from pathlib import Path
import argparse,os,sys,subprocess,tempfile,shutil,json,hashlib,time

CODE=Path(__file__).resolve().parent
ROOT=CODE.parent

def run(python,script,args=()):
    env=os.environ.copy()
    env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONMALLOC='malloc')
    print('RUN',Path(script).name,*map(str,args),flush=True)
    subprocess.run([str(python),'-B','-u',str(script),*map(str,args)],cwd=ROOT,env=env,check=True)

def compare(python,out,jobs):
    """Temporary checkpoints are omitted; keep only regenerable scientific outputs."""
    import pandas as pd
    for question in ['q1','q2']:
        dest=out/'方法对比'/question
        dest.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='mathorcup-compare-') as t:
            tmp=Path(t)
            if question=='q1':
                run(python,CODE/'comparison_q1.py',['--stage','compare','--data-dir',ROOT/'data','--output-dir',tmp,'--jobs',jobs])
                keep=['development_comparison.csv','development_fold_metrics.csv','locked_test_results.json','selected_method.json','protocol_before_comparison.json','split_manifest.csv']
                d=pd.read_csv(tmp/'development_comparison.csv')
                d=d[(d.scope=='aroma_flavour30')&(d.method!='median_baseline')]
                d[['method','qwk','ordinal_mae','mae','spearman']].sort_values('qwk',ascending=False).to_csv(dest/'绘图开发集.csv',index=False,encoding='utf-8-sig')
            else:
                run(python,CODE/'comparison_q2.py',['--stage','compare','--data-dir',ROOT/'data','--out',tmp,'--repeats','2'])
                keep=['cv_all_metrics.csv','cv_method_comparison.csv','cv_per_dimension.csv','cv_manifest.csv','protocol.json','internal_leaders.json']
                d=pd.read_csv(tmp/'cv_method_comparison.csv');d=d[d.pool=='all231']
                d[['method','primary_nmse','original_minus_candidate_nmse','ci95_low','ci95_high']].sort_values('primary_nmse').to_csv(dest/'绘图方法对比.csv',index=False,encoding='utf-8-sig')
            for f in keep:shutil.copy2(tmp/f,dest/f)

def check(out,complete=False):
    import pandas as pd,numpy as np
    inputs=['1.csv','2.csv','3.xlsx','4.csv','5.csv','6.csv','7.csv','8.xlsx','feature_mapping.csv','赛题A.pdf','数据说明.txt']
    for f in inputs:
        if not (ROOT/'data'/f).is_file():raise FileNotFoundError(f)
    a=pd.read_csv(ROOT/'数据/1.csv',dtype={'beer_id':str})
    s=pd.read_csv(out/'problem1_sensory_scores.csv',dtype={'beer_id':str})
    if set(a.beer_id)!=set(s.beer_id):raise AssertionError('Q1 sample identities differ')
    cols=[c for c in s if c not in ['beer','beer_id','tasting_category_fine','fold']]
    z=s[cols].to_numpy()
    if not(np.isfinite(z).all() and np.equal(z,np.floor(z)).all() and z.min()>=0 and z.max()<=6):raise AssertionError('Invalid grades')
    for f in ['q1/final_output_checks.json','verification/three_problem_checks.json']:
        if not(out/f).is_file():raise FileNotFoundError(f)
    q1=json.loads((out/'q1/final_output_checks.json').read_text(encoding='utf-8'))
    if not all(q1.get(k) is True for k in ['integer_grades','in_range','unique_beer_ids','all_samples_have_fold','model_roundtrip_checked']):raise AssertionError('Q1 verification failed')
    for f in ['verification/three_problem_checks.json','verification/verification_report.json']:
        if json.loads((out/f).read_text(encoding='utf-8')).get('passed') is not True:raise AssertionError(f)
    if len(s)!=len(a) or not s.beer_id.is_unique:raise AssertionError('Q1 row count/ID uniqueness failed')
    result=dict(data_files=len(inputs),q1_rows=len(s),q1_grade_columns=len(cols),q1_ids_preserved=True,q1_grades_integer_0_6=True)
    if complete:
        q1c=pd.read_csv(out/'方法对比/q1/绘图开发集.csv')
        q2c=pd.read_csv(out/'方法对比/q2/绘图方法对比.csv')
        full_q1=pd.read_csv(out/'方法对比/q1/development_comparison.csv')
        full_q1=full_q1[full_q1.scope=='aroma_flavour30']
        if len(q1c)!=14 or len(full_q1)!=15 or 'median_baseline' not in full_q1.method.to_list() or len(q2c)!=8:raise AssertionError('Incomplete method comparisons')
        if not np.isfinite(q1c.qwk).all() or not np.isfinite(q2c.primary_nmse).all():raise AssertionError('Invalid comparison metrics')
        for f in ['方法对比/q1/locked_test_results.json','方法对比/q2/protocol.json',
                  'q3/generation_test_summary.csv','q3/transfer_test_summary.csv']:
            if not (out/f).is_file():raise FileNotFoundError(f)
        figures=ROOT/'figures'
        audit=json.loads((figures/'文件检查.json').read_text(encoding='utf-8'))
        if audit.get('figures_verified')!=22:raise AssertionError('Incomplete figure bundle')
        for row in audit['figures']:
            for suffix in ['.py','.png','.svg']:
                p=figures/(row['stem']+suffix)
                if not p.is_file() or p.stat().st_size==0:raise FileNotFoundError(p)
        sources=json.loads((figures/'data_sources.json').read_text(encoding='utf-8'))['inputs']
        for row in sources:
            path=(ROOT/row['file']).resolve()
            if ROOT not in path.parents:raise ValueError('Figure dependency outside this appendix')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise AssertionError('Figure source has changed: '+row['file'])
        result.update(complete_bundle_checked=True,q1_comparison_methods_including_baseline=len(full_q1),q1_plot_combinations=len(q1c),q2_comparison_methods=len(q2c),
                      figures=22,figure_input_hashes_verified=len(sources))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['all','final','compare','figures','check'],default='all')
    ap.add_argument('--plot-python',type=Path,help='Python executable from the separate plotting environment')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'结果')
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--overwrite',action='store_true')
    a=ap.parse_args();out=a.output_dir.resolve();started=time.perf_counter()
    if a.stage in ['all','final']:
        args=['--output-dir',out,'--bootstrap','500','--jobs',a.jobs,'--compare-q3']
        if a.overwrite:args+=['--overwrite']
        run(sys.executable,CODE/'main.py',args)
        # Detailed generation audit arrays are temporary diagnostics, not submitted tables.
        audits=out/'q3/generation_audits'
        if audits.exists():shutil.rmtree(audits)
        logs=out/'日志'
        if logs.exists():shutil.rmtree(logs)
    if a.stage in ['all','compare']:compare(sys.executable,out,a.jobs)
    if a.stage in ['all','figures']:
        if out!=ROOT/'结果':raise ValueError('Figures read sibling 结果; use the default output directory for drawing.')
        run(a.plot_python or sys.executable,ROOT/'figures/run_all.py')
    if a.stage in ['all','final','check']:
        result=check(out,complete=a.stage in ['all','check'])
        result.update(stage=a.stage,seconds=round(time.perf_counter()-started,3),python=sys.version.split()[0],
            data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'data').iterdir()) if p.is_file()},
            code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CODE.glob('*.py'))})
        (out/'复现核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('COMPLETE',a.stage,round(time.perf_counter()-started,2),'seconds',flush=True)

if __name__=='__main__':main()
