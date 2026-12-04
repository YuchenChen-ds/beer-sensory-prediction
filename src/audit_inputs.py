"""逐项尺度、重复最小值、标签与Top-3化学元数据审计；不改原始数值。"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from utils import load_training,save_json as js
def csv(p,rows):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')
def run_audit(a,x,y,features,dims,data_dir,results,output_dir):
    out=output_dir;out.mkdir(parents=True,exist_ok=True)
    cal=pd.read_excel(data_dir/'8.xlsx',sheet_name='Calibrated chemical dataset')
    cal['beer']=cal.beer.astype(str)
    assert cal.beer.is_unique and set(cal.beer)==set(a.beer)
    cal=cal.set_index('beer').loc[a.beer].reset_index()
    assert cal.tasting_category_fine.astype(str).tolist()==a.tasting_category_fine.tolist()
    scale=[];mins=[]
    for j,f in enumerate(features):
        v=x[:,j];finite=v[np.isfinite(v)];mn=float(finite.min())
        mins.append(dict(feature=f,minimum=mn,count_at_min=int(np.sum(finite==mn)),n_observed=len(finite),
            missing=int(np.isnan(v).sum()),negative_count=int(np.sum(finite<0)),
            is_detection_limit='unverified; repetition alone is insufficient'))
        if f not in cal:continue
        c=pd.to_numeric(cal[f],errors='coerce').to_numpy(float)
        for transform in ['raw','log10','ln']:
            ok=np.isfinite(v)&np.isfinite(c)
            if transform!='raw':ok&=c>0
            if ok.sum()<3:continue
            z=c[ok] if transform=='raw' else np.log10(c[ok]) if transform=='log10' else np.log(c[ok])
            rmse=float(np.sqrt(np.mean((v[ok]-z)**2)));den=max(float(np.std(v[ok])),1e-12)
            scale.append(dict(feature=f,transform=transform,n=int(ok.sum()),direct_rmse=rmse,normalized_rmse=rmse/den,
                close_fraction=float(np.mean(np.isclose(v[ok],z,rtol=1e-5,atol=1e-6))),
                caveat='identity evidence on paired values; does not independently establish physical units'))
    csv(out/'scale_identity_candidates.csv',scale);csv(out/'repeated_minimum_audit.csv',mins)
    best=pd.DataFrame(scale).sort_values(['feature','direct_rmse']).groupby('feature',as_index=False).first()
    best['identity_supported']=best.close_fraction>=.99
    csv(out/'scale_best_identity.csv',best)
    csv(out/'label_grid_check.csv',[dict(dimension=d,unique_values=int(len(np.unique(y[:,j]))),
        single_integer_affine_explanation_possible=bool(len(np.unique(y[:,j]))<=7)) for j,d in enumerate(dims)])
    thresholds=pd.read_excel(data_dir/'8.xlsx',sheet_name='Sensory thresholds')
    sensory=pd.read_excel(data_dir/'8.xlsx',sheet_name='Sensory names')
    ev=pd.read_csv(results/'q2/top3_evidence.csv');rows=[]
    for rec in ev.to_dict('records'):
        meta=thresholds[thresholds.field_name_R==rec['compound']]
        ds=sensory[sensory.R_name==rec['dimension']]
        def values(frame,col):return ';'.join(sorted(set(frame[col].dropna().astype(str)))) if col in frame else ''
        origins=set(meta.origin_paper.dropna().astype(str));cats=set(ds.Category.dropna().astype(str))
        row=dict(**rec,chemical_name=values(meta,'chemical_name'),origin=values(meta,'origin_paper'),
            sensory_category=values(ds,'Category'),source_match=bool(origins&cats),
            metadata_rows=len(meta),threshold_mean=values(meta,'threshold_mean'),threshold_unit=values(meta,'unit'),
            scale_identity=str(best.loc[best.feature==rec['compound'],'transform'].iloc[0]) if (best.feature==rec['compound']).any() else '',
            unit_verification='not established by this audit',threshold_exceedance='not calculated without verified unit equivalence')
        rows.append(row)
    csv(out/'top3_chemical_evidence.csv',rows)
    js(out/'audit_summary.json',dict(n_scale_features=len(best),identity_supported=int(best.identity_supported.sum()),
        repeated_minimum_ge5=sum(r['count_at_min']>=5 for r in mins),threshold_rows=len(thresholds),
        threshold_nonmissing=int(thresholds.threshold_mean.notna().sum()),
        source_match_rate_in_metadata=float(pd.DataFrame(rows).query('metadata_rows>0').source_match.mean()),
        input_rewritten=False,n_targets_more_than_7_unique=sum(len(np.unique(y[:,j]))>7 for j in range(y.shape[1]))))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent.parent/'data')
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent.parent/'结果')
    args=parser.parse_args()
    a,x,y,features,dims=load_training(args.data_dir)
    run_audit(a,x,y,features,dims,args.data_dir,args.results,args.results/'数据审计')
