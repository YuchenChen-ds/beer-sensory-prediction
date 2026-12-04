"""Verify serialized Q1/Q3 models, official output integrity and defect guards."""
from pathlib import Path
import argparse
import json
import pickle
import numpy as np
import pandas as pd
from joblib import load
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import problem3 as q
import problem1 as q1

ROOT=Path(__file__).resolve().parent.parent

def verify(results,data):
    a,x,Y,y,features,dims=q.read_data(data)
    out=results/'q3';folder=out/'final'
    with (results/'q1'/'problem1_final_model.pkl').open('rb') as h:model=pickle.load(h)
    assert model['features']==features and model['dims']==dims
    with threadpool_limits(limits=1):
        p,g=q.sensory_predict(model,x);rp,rg=q1.predict_selected(model,x)
    assert np.allclose(p,rp,atol=1e-13,rtol=0) and np.array_equal(g,rg)
    spectra=pd.read_csv(folder/'generated_individual_spectra.csv')
    portraits=pd.read_csv(folder/'generated_individual_portraits.csv')
    assert len(spectra)==len(set(y))*100==len(portraits)
    assert np.isfinite(spectra[features].to_numpy()).all()
    assert np.isin(portraits.filter(regex='^grade__'),np.arange(7)).all()
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['official_generator']=='legacy_gaussian'
    state=load(folder/'baseline_generator_state.joblib')
    gen=q.ConditionalGenerator(state['method']);coord=q.Coordinates()
    coord.__dict__.update(state['coord']);gen.__dict__.update(state);gen.coord=coord
    for style in gen.styles:
        generated=gen.sample(style,100,88000+gen.styles.index(style))
        assert np.allclose(generated,spectra.loc[spectra['style']==style,features],atol=1e-8,rtol=1e-12)
    with threadpool_limits(limits=1):
        cp,cg=q.sensory_predict(model,spectra[features].to_numpy())
    assert np.allclose(cp,portraits[['continuous__'+d for d in dims]],atol=1e-12)
    assert np.array_equal(cg,portraits[['grade__'+d for d in dims]])
    paired=pd.read_csv(folder/'transfer_selected_spectra.csv',dtype={'beer_id':str})
    s=paired[paired.kind=='source'].reset_index(drop=True)
    t=paired[paired.kind=='transferred'].reset_index(drop=True)
    assert s.beer_id.equals(t.beer_id)
    source=a.loc[a.tasting_category_fine=='Pils/Lager'].reset_index(drop=True)
    assert s.beer_id.equals(source.beer_id)
    assert np.allclose(s[features],source[features],equal_nan=True)
    complete=s[q.CHEM].notna().all(1)
    for c in q.CHEM:
        finite=s[c].notna()
        assert (t.loc[finite,c]<=s.loc[finite,c]+1e-9).all()
    assert np.allclose(s.loc[~complete,features],t.loc[~complete,features],equal_nan=True)
    ps=pd.read_csv(folder/'transfer_selected_portraits.csv',dtype={'beer_id':str})
    bs=ps[ps.kind=='source'].reset_index(drop=True)
    ts=ps[ps.kind=='transferred'].reset_index(drop=True)
    assert np.array_equal(bs.beer_id,ts.beer_id)
    assert (ts[['grade__'+d for d in q.DEFECT]].to_numpy()<=bs[['grade__'+d for d in q.DEFECT]].to_numpy()).all()
    rows=pd.read_csv(folder/'transfer_all_methods_per_source.csv')
    selected=rows[rows.method=='strict_multistart_grade_guard']
    assert selected.predicted_grade_rises.sum()==0 and selected.chemical_rises.sum()==0
    assert selected.loc[~selected.unchanged,'support_ok'].all()
    # Small scalar example checks the corrected proper score expression.
    co=q.Coordinates().fit(np.array([[0.],[2.]]))
    mm=q.generator_metrics(np.array([[0.],[2.]]),np.array([[1.]]),np.array([[0.],[2.]]),co,1.)
    assert abs(mm['energy_score'])<1e-14 and abs(mm['crps'])<1e-14
    vv=q.joint_metrics(np.array([[0.,0.],[1.,1.]]),np.array([[2.,2.]]),np.array([[0.,0.],[1.,1.]]))
    assert vv['variogram_all']==0. and vv['variogram_strong']==0.
    # Per-style diagnostics: compare generated neighbours with real leave-one-out neighbours.
    co=q.Coordinates().fit(x);zx=co.z(x)
    xx=cdist(zx,zx);np.fill_diagonal(xx,np.inf)
    loo=xx.min(1);generated_z=co.z(spectra[features].to_numpy())
    distances=cdist(generated_z,zx).min(1);diagnostics=[]
    for style in gen.styles:
        real=y==style; mask=spectra['style'].to_numpy()==style
        threshold=float(np.quantile(loo[real],.01))
        joint=q.joint_metrics(generated_z[mask],zx[real],zx)
        diagnostics.append(dict(style=style,n_real=int(real.sum()),n_generated=int(mask.sum()),
            **joint,quality_scope='full-data diagnostic, NOT holdout distribution score',
            nearest_training_median=float(np.median(distances[mask])),
            real_loo_median=float(np.median(loo[real])),loo_q01_threshold=threshold,
            generated_below_real_loo_q01=float(np.mean(distances[mask]<threshold)),
            exact_copy_rate=float(np.mean(distances[mask]<1e-7)),
            interpretation='proximity diagnostics, not proof of memorization or generalization'))
    q.save_csv(folder/'generation_per_style_distance_audit.csv',diagnostics)
    result=dict(passed=True,q1_adapter_max_abs_error=float(np.max(np.abs(p-rp))),
        n_generated=len(spectra),n_styles=len(gen.styles),n_features=len(features),n_targets=len(dims),
        baseline_serialization_replay=True,portraits_recomputed_and_checked=True,
        source_beers=len(s),complete_protected_baselines=int(complete.sum()),
        blocked_unchanged=int((~complete).sum()),chemical_rises=0,predicted_relative_grade_rises=0,
        transfer_mean_distance_gain=float(selected.target_distance_gain.mean()),
        conditional_generation_not_defect_constrained=True,
        limitations=['Full-data demonstration is not holdout evidence',
                    'Relative grades can stay fixed while continuous defect predictions rise',
                    'Stale hops lacks a verified single-compound constraint',
                    'No proof of physically achievable brewing interventions'])
    q.save_json(results/'verification'/'three_problem_checks.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,default=ROOT/'结果')
    ap.add_argument('--data-dir',type=Path,default=ROOT/'data')
    args=ap.parse_args()
    verify(args.results,args.data_dir)
