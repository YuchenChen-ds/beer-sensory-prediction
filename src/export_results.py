"""统一结果文件名，导出评分卡长表，并核验根目录交付文件。"""
from pathlib import Path
import argparse
import shutil
import pandas as pd
from utils import read_csv,save_json,sha256

def export(results,data):
    results=Path(results)
    scores=results/'problem1_sensory_scores.csv'
    checks={}
    if scores.exists():
        frame=read_csv(scores)
        dims=[d for d in frame if d!='beer_id']
        assert frame.beer_id.is_unique and frame[dims].isin(range(7)).all().all()
        cards=frame.melt(id_vars='beer_id',var_name='sensory_dimension',value_name='relative_grade_0_6')
        cards['domain']=cards.sensory_dimension.map(lambda d:'Aroma' if d.startswith('A_') else 'Flavour' if d.startswith('F_') else 'Other')
        cards['prediction_scope']='OOF' if (results/'q1/problem1_scores_oof_all50.csv').exists() else 'new_data_inference'
        cards.to_csv(results/'problem1_scorecards.csv',index=False,encoding='utf-8-sig')
        checks['q1']=dict(samples=len(frame),targets=len(dims),scorecard_rows=len(cards))
    source=results/'q3/final/generated_individual_spectra.csv'
    if source.exists():
        for src,dst in [('generated_individual_spectra.csv','problem3_generated_spectra.csv'),
                        ('generated_individual_portraits.csv','problem3_sensory_portraits.csv'),
                        ('transfer_selected_spectra.csv','problem3_transfer_spectra.csv'),
                        ('transfer_selected_portraits.csv','problem3_transfer_portraits.csv')]:
            shutil.copy2(source.parent/src,results/dst)
        checks['q3']=dict(generated_rows=len(pd.read_csv(source)),
            full_data_demonstration=True,physical_intervention_verified=False)
    checks['root_csv_sha256']={p.name:sha256(p) for p in sorted(results.glob('*.csv'))}
    save_json(results/'verification/delivery_files.json',checks)
    print(checks,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent.parent/'data')
    args=parser.parse_args();export(args.results,args.data_dir)
