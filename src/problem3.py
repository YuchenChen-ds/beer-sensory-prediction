"""Reproducible Q3 comparisons. No model, scaler or calibration is fitted to test rows.

Run with --stage compare (development selection and locked test) or --stage final
(full-data generation and transfer demonstration after selection).
"""
from __future__ import annotations
import argparse, hashlib, json, pickle, sys, time, warnings
from pathlib import Path
from decimal import Decimal
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtr, ndtri
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
DEFAULT_DATA=ROOT.parent/'data'
Q1_CODE=ROOT
Q1_MODEL=ROOT.parent/'结果'/'q1'/'problem1_final_model.pkl'
DEFAULT_OUTPUT=ROOT.parent/'结果'/'q3'
IDS=['beer','beer_id','tasting_category_fine']
CHEM=['DMS','X2.3.butanedione','X4VG','X.E..2.nonenal','iron']
DEFECT=['dms','diacetyl','X4vg','t2n','metallic','stale_hops']
GEN=['legacy_gaussian','pooled_gaussian_k10','pooled_gaussian_k30','copula_k10','copula_k30','smoothed_bootstrap_h015','smoothed_bootstrap_h030']
TRANSFER=['legacy_threshold_grade_guard','strict_shift','strict_shift_grade_guard','strict_multistart_grade_guard','strict_multistart_soft_guard']

def save_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')

def save_csv(p,obj):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(obj).to_csv(p,index=False,encoding='utf-8-sig')

def split_style(y,indices,seed):
    rng=np.random.default_rng(seed);tr=[];va=[]
    for s in sorted(set(y[indices])):
        ix=np.array(indices)[y[indices]==s].copy();rng.shuffle(ix)
        n=max(1,int(np.floor(len(ix)*.2+.5)))
        n=min(n,len(ix)-1)
        va.extend(ix[:n]);tr.extend(ix[n:])
    return np.sort(tr),np.sort(va)

def read_data(data):
    a=pd.read_csv(data/'1.csv',dtype={'beer_id':str})
    b=pd.read_csv(data/'4.csv',dtype={'beer_id':str})
    if a.beer.duplicated().any() or b.beer.duplicated().any():raise ValueError('duplicate beer')
    b=b.set_index('beer').loc[a.beer].reset_index()
    if not (a.tasting_category_fine==b.tasting_category_fine).all():raise ValueError('mismatched style')
    # Attachment 4 rounds long barcodes using scientific notation; match beer and
    # verify compatibility with its explicitly recorded decimal precision.
    for exact,rounded in zip(a.beer_id,b.beer_id):
        xx,zz=Decimal(exact),Decimal(rounded)
        if abs(xx-zz)>Decimal(10)**zz.as_tuple().exponent/2:
            raise ValueError('barcode discrepancy beyond rounding precision')
    f=[c for c in a if c not in IDS];dims=[c for c in b if c not in IDS]
    return a,a[f].to_numpy(float),b[dims].to_numpy(float),a.tasting_category_fine.to_numpy(str),f,dims

class Coordinates:
    def fit(self,x):
        self.med=np.nanmedian(x,axis=0)
        if not np.isfinite(self.med).all():raise ValueError('all-missing training feature')
        xx=self.fill(x);self.mean=xx.mean(0);self.sd=xx.std(0)
        self.sd=np.where(self.sd<1e-8,1.,self.sd)
        self.lo=xx.min(0);self.hi=xx.max(0)
        return self
    def fill(self,x):return np.where(np.isnan(x),self.med,x)
    def z(self,x):return (self.fill(x)-self.mean)/self.sd
    def inv(self,z):return z*self.sd+self.mean

def root_cov(c):
    c=(c+c.T)/2;w,v=np.linalg.eigh(c)
    return v*np.sqrt(np.maximum(w,1e-9))[None,:]

class ConditionalGenerator:
    def __init__(self,method):self.method=method
    def fit(self,x,y):
        self.coord=Coordinates().fit(x);self.x=self.coord.fill(x);self.y=np.asarray(y)
        self.styles=sorted(set(y));self.z=self.coord.z(self.x)
        self.qt=None
        if self.method.startswith('copula'):
            self.qt=QuantileTransformer(n_quantiles=min(len(x),200),output_distribution='normal',subsample=None,random_state=42)
            # A shared training marginal preserves monotonicity and observed support.
            self.t=self.qt.fit_transform(self.x)
        else:self.t=self.z
        residual=self.t.copy()
        for s in self.styles:residual[self.y==s]-=self.t[self.y==s].mean(0)
        self.pooled=LedoitWolf().fit(residual).covariance_
        self.params={};self.audit=[]
        for s in self.styles:
            rows=self.t[self.y==s];n=len(rows);mu=rows.mean(0)
            if self.method=='legacy_gaussian':
                rz=self.z[self.y==s];rz=rz-rz.mean(0)
                if n>=10:
                    cov=LedoitWolf().fit(rz).covariance_
                    # Algebraically identical to the old sd division/re-multiplication,
                    # with diagonal replaced by the empirical variance.
                    np.fill_diagonal(cov,np.maximum(rz.std(0),1e-8)**2)
                else:cov=np.diag(rz.var(0)+1e-8)
                try:
                    factor=np.linalg.cholesky(cov+1e-8*np.eye(len(mu)));fallback=False
                except np.linalg.LinAlgError:
                    factor=np.diag(np.sqrt(np.diag(cov)+1e-8));fallback=True
                self.params[s]=(mu,factor)
                self.audit.append(dict(style=s,n=n,cholesky_diagonal_fallback=fallback))
            else:
                k=10 if self.method.endswith('k10') else 30
                w=n/(n+k)
                local=np.cov(rows,rowvar=False,ddof=1) if n>1 else self.pooled
                cov=w*local+(1-w)*self.pooled
                self.params[s]=(mu,root_cov(cov))
        self.pool_root=root_cov(self.pooled)
        return self
    def sample(self,style,n,seed):
        rng=np.random.default_rng(seed);mu,L=self.params[style]
        if self.method.startswith('smoothed_bootstrap'):
            h=.15 if self.method.endswith('015') else .30
            rows=self.t[self.y==style]
            t=rows[rng.integers(len(rows),size=n)]+h*(rng.standard_normal((n,len(mu)))@self.pool_root.T)
        else:
            eps=rng.standard_normal((n,len(mu)))
            perturb=eps@L.T
            if self.method=='legacy_gaussian':
                perturb-=perturb.mean(0)
                xx=self.coord.inv(mu+perturb)
                real=self.x[self.y==style]
                fac=np.sqrt(real.var(0).sum()/max(xx.var(0).sum(),1e-12)) if len(real)>1 else 1.
                raw=real.mean(0)+(xx-real.mean(0))*fac
                lo,hi=np.quantile(self.x,[.005,.995],axis=0)
                return np.clip(raw,lo,hi)
            t=mu+perturb
        raw=self.qt.inverse_transform(t) if self.qt is not None else self.coord.inv(t)
        return np.clip(raw,self.coord.lo,self.coord.hi)

def generator_metrics(g,real,train,coord,gamma):
    A=coord.z(g);B=coord.z(real);T=coord.z(train);m=len(A)
    dAA=cdist(A,A)/np.sqrt(A.shape[1]);dAB=cdist(A,B)/np.sqrt(A.shape[1])
    # Pair correction is essential: sample-size dependent V-statistics are avoided.
    energy=dAB.mean()-.5*dAA.sum()/(m*(m-1))
    absAB=np.abs(A[:,None,:]-B[None,:,:]).mean()
    # n<=128, d=231, safe pair array (~30MB).
    absAA=np.abs(A[:,None,:]-A[None,:,:]).sum()/(m*(m-1)*A.shape[1])
    crps=absAB-.5*absAA
    KAA=np.exp(-gamma*cdist(A,A,'sqeuclidean'));KAB=np.exp(-gamma*cdist(A,B,'sqeuclidean'))
    kernel=(KAA.sum()-np.trace(KAA))/(m*(m-1))-2*KAB.mean()
    nn=cdist(A,T).min(1);true_nn=cdist(B,T).min(1)
    return dict(energy_score=float(energy),crps=float(crps),kernel_score=float(kernel),
                nearest_train_median=float(np.median(nn)),real_nearest_train_median=float(np.median(true_nn)),
                exact_copy_rate=float(np.mean(nn<1e-7)),generated_std_mean=float(A.std(0).mean()),
                style_train_std_mean=float(T.std(0).mean()),
                dispersion_ratio=float(A.std(0).mean()/T.std(0).mean()) if len(T)>1 and T.std(0).mean()>1e-6 else np.nan)

def fit_evaluators(x,y):
    coord=Coordinates().fit(x);z=coord.z(x)
    return coord,{
        'knn5':KNeighborsClassifier(n_neighbors=5).fit(z,y),
        'logistic':LogisticRegression(C=1.,class_weight='balanced',max_iter=2000,random_state=42).fit(z,y),
        'extra_trees':ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,max_features=.7,class_weight='balanced',random_state=42,n_jobs=4).fit(z,y)}

def real_evaluator_metrics(ec,models,x,y):
    return [dict(evaluator=k,real_top1=accuracy_score(y,m.predict(ec.z(x))),real_balanced_accuracy=balanced_accuracy_score(y,m.predict(ec.z(x)))) for k,m in models.items()]

def generation_round(x,y,tr,va,tag,methods,out,n=128):
    rows=[];ec,models=fit_evaluators(x[tr],y[tr]);ev=real_evaluator_metrics(ec,models,x[va],y[va])
    for r in ev:r['round']=tag
    dist=pdist(ec.z(x[tr]),metric='sqeuclidean');gamma=1/max(np.median(dist[dist>0]),1e-12)
    for mi,method in enumerate(methods):
        gen=ConditionalGenerator(method).fit(x[tr],y[tr])
        save_json(out/f'{tag}_{method}_covariance_audit.json',gen.audit)
        for si,s in enumerate(gen.styles):
            g=gen.sample(s,n,seed=77000+si)
            r=dict(round=tag,method=method,style=s,n_train=int(np.sum(y[tr]==s)),n_valid=int(np.sum(y[va]==s)))
            r.update(generator_metrics(g,x[va][y[va]==s],x[tr][y[tr]==s],ec,gamma))
            r.update(joint_metrics(ec.z(g),ec.z(x[va][y[va]==s]),ec.z(x[tr])))
            for key,m in models.items():r[f'{key}_generated_top1']=float(np.mean(m.predict(ec.z(g))==s))
            rows.append(r)
        print(f'[generation {tag}] {method} energy={np.mean([r["energy_score"] for r in rows if r["method"]==method]):.6f}',flush=True)
    return rows,ev

def joint_metrics(g,real,train):
    """阶数0.5 variogram score；等权特征对，强相关对仅由训练侧确定。"""
    pairs=np.column_stack(np.triu_indices(g.shape[1],1))
    corr=np.corrcoef(train,rowvar=False)
    strength=np.abs(np.nan_to_num(corr[pairs[:,0],pairs[:,1]],nan=0.))
    strong=pairs[strength>=.6]
    if len(strong)>1000:
        strong=pairs[np.argsort(-strength,kind='stable')[:1000]]
    def score(pp):
        if len(pp)==0:return None
        total=0.
        for k in range(0,len(pp),1024):
            chunk=pp[k:k+1024]
            expected=(np.abs(g[:,chunk[:,0]]-g[:,chunk[:,1]])**.5).mean(0)
            truth=np.abs(real[:,chunk[:,0]]-real[:,chunk[:,1]])**.5
            total+=float(((truth-expected)**2).sum())
        return total/(len(real)*len(pp))
    return dict(variogram_all=score(pairs),variogram_strong=score(strong),
        n_variogram_pairs=len(pairs),n_strong_pairs=len(strong))

def load_q1_module(path):
    sys.path.insert(0,str(path))
    import problem1 as mod
    return mod

def sensory_fit(x,Y,y,dims,q1code):
    mod=load_q1_module(q1code)
    # Exact confirmed method, recalibrated entirely within current training rows.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return mod.train_selected('extra_trees__dm',x,Y,y,4,dims)

def sensory_predict(model,x):
    # The confirmed ExtraTrees bundle uses standard sklearn objects and numeric cuts.
    preds=[]
    for reg in model['regressors']:
        if reg['kind']!='extra_trees':raise ValueError('Expected confirmed ExtraTrees Q1')
        reg['joint'].n_jobs=1
        preds.append(reg['joint'].predict(reg['imputer'].transform(x)))
    p=np.mean(preds,axis=0);cuts=np.asarray(model['readout_thresholds'])
    g=(p[:,:,None]>=cuts[None,:,:]).sum(2)
    return p,g

def get_caps(src,features,policy='strict'):
    ix=[features.index(c) for c in CHEM]
    caps=src[ix].copy()
    if policy=='legacy':
        # Faithfully mirror the original gate. Iron was not protected there;
        # no trans-2-nonenal threshold means cap it at its source coordinate.
        tau=[np.log10(19.),.09,np.log10(.2),None,np.inf]
        for j,value in enumerate(tau):
            if value is not None:
                caps[j]=np.maximum(caps[j],value)
    return ix,caps

def candidate_pool(src,training_x,training_y,generator,target,features,mode):
    coord=generator.coord
    filled=coord.fill(training_x);target_x=filled[training_y==target]
    source_x=filled[training_y=='Pils/Lager']
    direction=target_x.mean(0)-source_x.mean(0)
    alpha=np.linspace(0,1,21)
    if 'multistart' in mode:
        # All search seeds are training-only: real target endpoints and conditional draws.
        draws=generator.sample(target,48,914)
        endpoints=np.vstack([src+direction,target_x.mean(0),target_x,draws])
        pools=src[None,None,:]+alpha[None,:,None]*(endpoints[:,None,:]-src[None,None,:])
        a=pools.reshape(-1,len(src))
    else:a=src+alpha[:,None]*direction
    # Include identity as an explicit fallback, and never silently move a source into bounds.
    lo=np.minimum(coord.lo,src);hi=np.maximum(coord.hi,src)
    a=np.clip(a,lo,hi)
    ix,cap=get_caps(src,features,'legacy' if mode.startswith('legacy') else 'strict')
    a[:,ix]=np.minimum(a[:,ix],cap)
    return np.vstack([src,a])

def transfer_run(x,Y,y,features,dims,tr,sources,generator,model,tag,methods):
    coord,ev=fit_evaluators(x[tr],y[tr]);training=coord.fill(x[tr]);zt=coord.z(training)
    nntrain=cdist(zt,zt);np.fill_diagonal(nntrain,np.inf)
    support_cap=np.quantile(nntrain.min(1),.95)
    target='Tripel';tx=training[y[tr]==target];tz=coord.z(tx)
    di=[dims.index(d) for d in DEFECT];yscale=np.maximum(Y[tr].std(0)[di],1e-6)
    out=[];detail=[];outputs={m:[] for m in methods}
    for source_index in sources:
        raw=x[source_index]
        missing_protected=[c for c in CHEM if not np.isfinite(raw[features.index(c)])]
        src=coord.fill(raw);sp,sg=sensory_predict(model,src[None,:]);sp=sp[0];sg=sg[0]
        zsrc=coord.z(src);base_dist=np.sort(cdist(zsrc[None,:],tz)[0])[:3].mean()/np.sqrt(len(src))
        for method in methods:
            # Fail closed for incomplete baselines: no active migration, never
            # claim that a training-median replacement is a measured baseline.
            cand=src[None,:] if missing_protected else candidate_pool(src,x[tr],y[tr],generator,target,features,method)
            pp,gg=sensory_predict(model,cand)
            z=coord.z(cand);dtarget=np.sort(cdist(z,tz),axis=1)[:,:3].mean(1)/np.sqrt(len(src))
            movement=np.sqrt(np.mean((z-zsrc)**2,axis=1))
            positive=np.maximum((pp[:,di]-sp[di])/yscale,0).mean(1)
            near=cdist(z,zt).min(1)
            rises=(gg[:,di]>sg[di]).sum(1)
            eligible=near<=support_cap+1e-10
            # Identity is always retained as fallback; its support status is reported.
            eligible[0]=True
            if method.endswith('grade_guard'):
                eligible&=rises==0
            if method=='strict_multistart_soft_guard':
                # Missing single-molecule stale-hops mapping gets a model-only guard.
                sd=dims.index('stale_hops');eligible&=gg[:,sd]<=sg[sd]
            objective=dtarget+.15*movement+.25*positive
            if method.startswith('legacy') or method=='strict_shift_grade_guard':
                # Old algorithm chooses the largest feasible grid step.
                feasible=np.flatnonzero(eligible);idx=int(feasible[-1])
            elif method=='strict_shift':
                # Matched mean-shift endpoint rather than selecting on its evaluator.
                feasible=np.flatnonzero(eligible);idx=int(feasible[-1])
            else:idx=int(np.argmin(np.where(eligible,objective,np.inf)))
            chosen=cand[idx];outputs[method].append(raw.copy() if missing_protected else chosen)
            chem_ix=[features.index(c) for c in CHEM]
            row=dict(round=tag,method=method,source_index=int(source_index),target_distance_before=float(base_dist),
                     status='blocked_missing_protected' if missing_protected else 'evaluated',
                     missing_protected=';'.join(missing_protected),chemical_fully_verified=not bool(missing_protected),
                     target_distance_after=float(dtarget[idx]),target_distance_gain=float((base_dist-dtarget[idx])/max(base_dist,1e-12)),
                     displacement_rms=float(movement[idx]),unchanged=bool(movement[idx]<1e-8),
                     chemical_rises=int(np.sum(chosen[chem_ix]>src[chem_ix]+1e-9)),
                     predicted_grade_rises=int(rises[idx]),predicted_continuous_rises=int(np.sum(pp[idx,di]>sp[di]+1e-9)),
                     max_normalized_continuous_increase=float(np.maximum((pp[idx,di]-sp[di])/yscale,0).max()),
                     support_distance=float(near[idx]),support_cap=float(support_cap),support_ok=bool(near[idx]<=support_cap+1e-10),
                     candidate_count=int(len(cand)),feasible_count=int(eligible.sum()))
            for key,e in ev.items():
                zs=np.vstack([zsrc,z[idx]])
                pred=e.predict(zs);prob=e.predict_proba(zs)[:,list(e.classes_).index(target)]
                row[f'{key}_target_before']=bool(pred[0]==target);row[f'{key}_target_after']=bool(pred[1]==target)
                row[f'{key}_target_probability_before']=float(prob[0]);row[f'{key}_target_probability_after']=float(prob[1])
            out.append(row)
            for j,c in enumerate(CHEM):
                k=features.index(c)
                detail.append(dict(round=tag,method=method,source_index=int(source_index),kind='chemical',dimension=c,before=float(raw[k]),after=float(raw[k] if missing_protected else chosen[k])))
            for k,d in enumerate(DEFECT):
                j=dims.index(d)
                detail.append(dict(round=tag,method=method,source_index=int(source_index),kind='predicted_sensory',dimension=d,
                                   before=float(sp[j]),after=float(pp[idx,j]),grade_before=int(sg[j]),grade_after=int(gg[idx,j])))
    for method in methods:
        rs=[r for r in out if r['method']==method]
        print(f'[transfer {tag}] {method}: n={len(rs)}, gain={np.mean([r["target_distance_gain"] for r in rs]):.4f}, KNN hits={sum(r["knn5_target_after"] for r in rs)}, chemical rises={sum(r["chemical_rises"] for r in rs)}, grade rises={sum(r["predicted_grade_rises"] for r in rs)}',flush=True)
    return out,detail,outputs

def paired_interval(df,base,selected,metric,group='style'):
    a=df[df.method==base].groupby(group)[metric].mean()
    b=df[df.method==selected].groupby(group)[metric].mean()
    d=(b-a).dropna().to_numpy();rng=np.random.default_rng(142)
    boot=d[rng.integers(len(d),size=(2000,len(d)))].mean(1)
    return dict(selected_minus_baseline=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),n_units=len(d),note='conditional on this fit/split; does not include selection uncertainty')

def compare(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    a,x,Y,y,f,dims=read_data(args.data)
    dev,test=split_style(y,np.arange(len(y)),20261027)
    save_json(out/'split.json',dict(development=dev.tolist(),locked_test=test.tolist()))
    save_csv(out/'split_beers.csv',[dict(beer=a.iloc[i].beer,beer_id=a.iloc[i].beer_id,style=y[i],partition='test' if i in test else 'development') for i in range(len(y))])
    genrows=[];evrows=[];splits=[]
    for k,seed in enumerate([101,202,303]):
        tr,va=split_style(y,dev,seed);splits.append((tr,va));tag=f'dev{k+1}'
        r,e=generation_round(x,y,tr,va,tag,GEN,out/'generation_audits')
        genrows.extend(r);evrows.extend(e)
    gd=pd.DataFrame(genrows);save_csv(out/'generation_development_per_style.csv',gd)
    means=gd.groupby('method',as_index=False).mean(numeric_only=True).sort_values('energy_score')
    save_csv(out/'generation_development_summary.csv',means)
    # Use within-split relative paired differences so changes in scale caused by
    # fold-specific standardizers do not dominate aggregation across repeats.
    split_scores=gd.groupby(['round','method']).energy_score.mean().unstack()
    relative=(split_scores.sub(split_scores['legacy_gaussian'],axis=0)
              .div(split_scores['legacy_gaussian'],axis=0)*100)
    rel_summary=relative.mean(0).sort_values()
    save_csv(out/'generation_development_relative_summary.csv',
             [dict(method=k,mean_relative_energy_change_pct=float(v),
                   split_changes_pct=';'.join(f'{z:.6f}' for z in relative[k].to_numpy()))
              for k,v in rel_summary.items()])
    chosen=str(rel_summary.index[0])
    save_json(out/'generation_selection_LOCKED.json',dict(method=chosen,
        primary='mean of three within-split relative macro energy-score changes versus legacy Gaussian (percent)',
        development_primary_relative_change_pct=float(rel_summary.iloc[0]),
        absolute_scores_retained_for_reporting=True))
    print('[LOCKED GENERATOR]',chosen,flush=True)
    transferrows=[];detail=[]
    for k,(tr,va) in enumerate(splits):
        print(f'[sensory fit dev{k+1}]',flush=True)
        sensory=sensory_fit(x[tr],Y[tr],y[tr],dims,args.q1_code)
        gen=ConditionalGenerator(chosen).fit(x[tr],y[tr])
        r,d,_=transfer_run(x,Y,y,f,dims,tr,va[y[va]=='Pils/Lager'],gen,sensory,f'dev{k+1}',TRANSFER)
        transferrows.extend(r);detail.extend(d)
    td=pd.DataFrame(transferrows);save_csv(out/'transfer_development_per_source.csv',td);save_csv(out/'transfer_development_constraints.csv',detail)
    tm=td.groupby('method',as_index=False).mean(numeric_only=True)
    tm['chemical_rises_total']=tm.method.map(td.groupby('method').chemical_rises.sum())
    tm['predicted_grade_rises_total']=tm.method.map(td.groupby('method').predicted_grade_rises.sum())
    save_csv(out/'transfer_development_summary.csv',tm)
    eligible=tm[(tm.chemical_rises_total==0)&(tm.predicted_grade_rises_total==0)]
    eligible=eligible.sort_values(['target_distance_gain','displacement_rms'],ascending=[False,True])
    chosen_transfer=str(eligible.iloc[0]['method'])
    save_json(out/'transfer_selection_LOCKED.json',dict(method=chosen_transfer,eligible_methods=eligible.method.tolist(),selection='development gain, feasible chemicals and six predicted relative grades'))
    print('[LOCKED TRANSFER]',chosen_transfer,flush=True)
    # Evaluation happens only after both methods have been written to LOCKED files.
    gr,er=generation_round(x,y,dev,test,'test',list(dict.fromkeys(['legacy_gaussian',chosen])),out/'generation_audits',n=256)
    save_csv(out/'generation_test_per_style.csv',gr);save_csv(out/'generation_test_summary.csv',pd.DataFrame(gr).groupby('method',as_index=False).mean(numeric_only=True))
    evrows.extend(er);save_csv(out/'real_style_evaluators.csv',evrows)
    save_json(out/'generation_test_paired_interval.json',paired_interval(pd.DataFrame(gr),'legacy_gaussian',chosen,'energy_score'))
    gen=ConditionalGenerator(chosen).fit(x[dev],y[dev]);sensory=sensory_fit(x[dev],Y[dev],y[dev],dims,args.q1_code)
    rr,dd,_=transfer_run(x,Y,y,f,dims,dev,test[y[test]=='Pils/Lager'],gen,sensory,'test',list(dict.fromkeys(['legacy_threshold_grade_guard','strict_shift_grade_guard',chosen_transfer])))
    save_csv(out/'transfer_test_per_source.csv',rr);save_csv(out/'transfer_test_constraints.csv',dd)
    save_csv(out/'transfer_test_summary.csv',pd.DataFrame(rr).groupby('method',as_index=False).mean(numeric_only=True))
    save_json(out/'selection.json',dict(generator=chosen,transfer=chosen_transfer,development_n=len(dev),test_n=len(test),test_source_n=int(np.sum(y[test]=='Pils/Lager')),q1_code=str(args.q1_code)))

def final(args):
    out=args.output;selection=json.loads((out/'selection.json').read_text(encoding='utf-8'))
    a,x,Y,y,f,dims=read_data(args.data);ix=np.arange(len(y))
    # Migration uses the development-locked candidate pool. Official generation
    # retains the Gaussian baseline because candidate superiority was unconfirmed.
    transfer_gen=ConditionalGenerator(selection['generator']).fit(x,y)
    gen=ConditionalGenerator('legacy_gaussian').fit(x,y)
    with args.q1_model.open('rb') as h:model=pickle.load(h)
    if model['features']!=f or model['dims']!=dims:raise ValueError('Q1 feature/target mismatch')
    allrows=[];portraits=[];fullaud=[];ec,models=fit_evaluators(x,y)
    for si,s in enumerate(gen.styles):
        g=gen.sample(s,100,88000+si);p,grade=sensory_predict(model,g)
        for k,row in enumerate(g):
            rec=dict(style=s,generated_id=f'{si+1:02d}-{k+1:03d}')
            rec.update(zip(f,row));allrows.append(rec)
            pr=dict(style=s,generated_id=rec['generated_id'])
            pr.update({f'continuous__{d}':p[k,j] for j,d in enumerate(dims)})
            pr.update({f'grade__{d}':int(grade[k,j]) for j,d in enumerate(dims)});portraits.append(pr)
        r=dict(style=s,n_train=int(np.sum(y==s)),n_generated=len(g))
        for key,m in models.items():r[key+'_target_rate']=float(np.mean(m.predict(ec.z(g))==s))
        r['exact_copy_rate']=float(np.mean(cdist(ec.z(g),ec.z(x)).min(1)<1e-7));fullaud.append(r)
    save_csv(out/'final'/'generated_individual_spectra.csv',allrows);save_csv(out/'final'/'generated_individual_portraits.csv',portraits)
    # Means of individual predictions, never prediction of an artificial mean chemical vector.
    save_csv(out/'final'/'style_portrait_mean.csv',pd.DataFrame(portraits).groupby('style',as_index=False).mean(numeric_only=True))
    save_csv(out/'final'/'generation_fullfit_diagnostics_NOT_HOLDOUT.csv',fullaud)
    rr,dd,outputs=transfer_run(x,Y,y,f,dims,ix,ix[y=='Pils/Lager'],transfer_gen,model,'fullfit_demo',TRANSFER)
    save_csv(out/'final'/'transfer_all_methods_per_source.csv',rr);save_csv(out/'final'/'transfer_constraint_details.csv',dd)
    save_csv(out/'final'/'transfer_all_methods_summary.csv',pd.DataFrame(rr).groupby('method',as_index=False).mean(numeric_only=True))
    selected=outputs[selection['transfer']];srcix=ix[y=='Pils/Lager'];rec=[];ports=[]
    for i,src in enumerate(srcix):
        for kind,vec in [('source',x[src]),('transferred',selected[i])]:
            row=dict(beer_id=a.iloc[src].beer_id,beer=int(a.iloc[src].beer),kind=kind,source_style='Pils/Lager',target_style='Tripel');row.update(zip(f,vec));rec.append(row)
            p,g=sensory_predict(model,vec[None,:]);rrr=dict(beer_id=a.iloc[src].beer_id,kind=kind)
            rrr.update({f'continuous__{d}':p[0,j] for j,d in enumerate(dims)});rrr.update({f'grade__{d}':int(g[0,j]) for j,d in enumerate(dims)});ports.append(rrr)
    save_csv(out/'final'/'transfer_selected_spectra.csv',rec);save_csv(out/'final'/'transfer_selected_portraits.csv',ports)
    # Portable state: only numpy, sklearn and builtin containers are serialized;
    # custom __main__ classes are not written to the model file.
    from joblib import dump
    state=vars(gen).copy();state['coord']=vars(gen.coord).copy()
    dump(state,out/'final'/'baseline_generator_state.joblib')
    other=vars(transfer_gen).copy();other['coord']=vars(transfer_gen.coord).copy()
    dump(other,out/'final'/'conditional_generator_state.joblib')
    save_json(out/'final'/'manifest.json',dict(selection=selection,official_generator='legacy_gaussian',transfer_candidate_generator=selection['generator'],n_generated=len(allrows),n_transferred=len(srcix),
        generated_features=len(f),targets=len(dims),q1_model_sha256=hashlib.sha256(args.q1_model.read_bytes()).hexdigest(),
        note='full-data illustrations, not test results; relative grades; no guaranteed physical brewing intervention'))

def generate_new(args):
    from joblib import load
    state_dir=getattr(args,'state_dir',None) or args.output
    state=load(state_dir/'final'/('baseline_generator_state.joblib' if args.generator=='baseline' else 'conditional_generator_state.joblib'))
    gen=ConditionalGenerator(state['method']);coord=Coordinates()
    coord.__dict__.update(state['coord']);gen.__dict__.update(state);gen.coord=coord
    if args.style not in gen.styles:raise ValueError(f'Unknown style. Allowed: {gen.styles}')
    if not 2<=args.n<=10000:raise ValueError('--n must be between 2 and 10000')
    a,x,Y,y,f,dims=read_data(args.data)
    g=gen.sample(args.style,args.n,args.seed)
    with args.q1_model.open('rb') as h:model=pickle.load(h)
    if model['features']!=f or model['dims']!=dims:raise ValueError('Q1 feature/target mismatch')
    p,grade=sensory_predict(model,g)
    records=pd.DataFrame(g,columns=f);records.insert(0,'style',args.style)
    save_csv(args.output/'new_generation'/'spectra.csv',records)
    ports=pd.concat([pd.DataFrame(p,columns=['continuous__'+d for d in dims]),pd.DataFrame(grade,columns=['grade__'+d for d in dims])],axis=1)
    save_csv(args.output/'new_generation'/'portraits.csv',ports)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['compare','final','generate'],default='compare');ap.add_argument('--data',type=Path,default=DEFAULT_DATA)
    ap.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);ap.add_argument('--q1-code',type=Path,default=Q1_CODE);ap.add_argument('--q1-model',type=Path,default=Q1_MODEL)
    ap.add_argument('--style',default='Tripel');ap.add_argument('--n',type=int,default=50);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--generator',choices=['baseline','development_selected'],default='baseline',help='Baseline retained because superiority of the candidate was not confirmed')
    ap.add_argument('--state-dir',type=Path,help='Generation model directory; defaults to --output')
    args=ap.parse_args();start=time.time()
    with threadpool_limits(limits=1):
        dict(compare=compare,final=final,generate=generate_new)[args.stage](args)
    save_json(args.output/f'runtime_{args.stage}.json',dict(seconds=time.time()-start,python=sys.version,argv=sys.argv))
    print('[DONE]',args.stage,'seconds',round(time.time()-start,1),flush=True)

if __name__=='__main__':main()
