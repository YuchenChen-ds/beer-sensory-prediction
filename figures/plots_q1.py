from plot_common import *
from matplotlib.lines import Line2D
from statistics import NormalDist

def predictions():
    d,ts=oof();ts=main30(ts)
    true=d[['true_continuous__'+t for t in ts]].to_numpy().ravel(); pred=d[['continuous__'+t for t in ts]].to_numpy().ravel()
    gt=d[['true_grade__'+t for t in ts]].to_numpy().ravel().astype(int);gp=d[['grade__'+t for t in ts]].to_numpy().ravel().astype(int)
    fig=plt.figure(figsize=(12,7.5),layout='constrained');gs=fig.add_gridspec(3,4,width_ratios=[2.5,.6,.12,2.3],height_ratios=[.6,2.5,.12])
    ax=fig.add_subplot(gs[1,0]);top=fig.add_subplot(gs[0,0],sharex=ax);side=fig.add_subplot(gs[1,1],sharey=ax);right=fig.add_subplot(gs[:2,3])
    hb=ax.hexbin(true,pred,gridsize=48,mincnt=1,cmap=SEQ,bins='log',linewidths=.15,rasterized=True)
    lim=padded_limits(np.r_[true,pred]);ax.plot(lim,lim,ls='--',c=CORAL,lw=1.3);ax.set(xlim=lim,ylim=lim,xlabel='真实连续感官值（附件原有尺度）',ylabel='OOF连续预测')
    top.hist(true,bins=50,color=TEAL,alpha=.75);top.axis('off');panel(top,'A','30维Aroma / Flavour · 250款OOF')
    side.hist(pred,bins=50,orientation='horizontal',color=PURPLE,alpha=.7);side.axis('off')
    fig.colorbar(hb,ax=ax,label='格内观测数（对数色阶）',shrink=.65,pad=.025)
    cm=np.zeros((7,7),int);np.add.at(cm,(gt,gp),1); norm=cm/cm.sum(axis=1,keepdims=True)*100
    im=heat(right,norm,xlabels=range(7),ylabels=range(7),cmap=SEQ,vmin=0,vmax=max(40,norm.max()))
    for i in range(7):
        for j in range(7):right.text(j,i,f'{norm[i,j]:.0f}',ha='center',va='center',fontsize=10,color='white' if norm[i,j]>norm.max()*.6 else INK)
    right.set(xlabel='预测相对等级',ylabel='参考相对等级');panel(right,'B','按真实等级行归一化（%）')
    fig.colorbar(im,ax=right,label='行占比（%）',shrink=.65,pad=.025)
    save(fig,'fig_06_q1_pred_scatter')

METHOD={'extra_trees':'ExtraTrees','original_ensemble':'LightGBM–HGB集成','lgb_original':'LightGBM',
 'ridge':'Ridge','hgb_smooth':'HGB（平滑）','hgb_original':'HGB','ordinal_hgb':'有序HGB','median_baseline':'中位数基线'}
def method_name(x):
    if '__' not in x:return METHOD.get(x,x)
    a,b=x.split('__');return METHOD.get(a,a)+' · '+{'dm':'分布匹配','direct':'直接切点','median':'中位等级','rounded_mean':'均值取整'}.get(b,b)
def comparison():
    """Redesigned 2026-10-29; preserve the existing run_all entry point."""
    from fig_07_q1_methods import draw
    draw()

def residuals():
    d,ts=oof();ts=main30(ts);y=d[['true_continuous__'+t for t in ts]].to_numpy();p=d[['continuous__'+t for t in ts]].to_numpy();r=y-p
    fig,axs=plt.subplots(2,2,figsize=(12,8.6),layout='constrained');a,b,c,e=axs.ravel()
    a.hist(r.ravel(),bins=55,density=True,color=TEAL,alpha=.7,edgecolor='white',lw=.4);a.axvline(0,color=MUTED,ls='--');a.axvline(r.mean(),color=CORAL,lw=1.5,label=f'均值 {r.mean():.3f}');a.set(xlabel='真实值 − OOF预测',ylabel='概率密度');a.legend();panel(a,'A','全部30维折外残差')
    hb=b.hexbin(p.ravel(),r.ravel(),gridsize=40,mincnt=1,bins='log',cmap=SEQ,linewidths=.15);b.axhline(0,color=CORAL,ls='--',lw=1);b.set(xlabel='OOF连续预测',ylabel='残差');panel(b,'B','残差与拟合值');fig.colorbar(hb,ax=b,label='观测数',shrink=.8)
    std=r.std(axis=0);rr=np.sort((r/np.where(std>0,std,1)).ravel()); probs=(np.arange(1,len(rr)+1)-.5)/len(rr); qq=np.array([NormalDist().inv_cdf(float(q)) for q in probs]); slope,intercept=np.polyfit(qq,rr,1); c.scatter(qq,rr,s=6,alpha=.4,color=PURPLE);c.plot(qq,slope*qq+intercept,color=CORAL,lw=1);c.set(xlabel='正态理论分位',ylabel='逐维标准化残差分位');panel(c,'C','Q-Q诊断（不作为正态性证明）')
    ma=np.mean(np.abs(r[:,:15]),axis=0);mf=np.mean(np.abs(r[:,15:]),axis=0);ii=np.arange(15)
    e.hlines(ii,np.minimum(ma,mf),np.maximum(ma,mf),color=LIGHT,lw=3);e.scatter(ma,ii,c=TEAL,s=30,label='Aroma',marker='o');e.scatter(mf,ii,c=CORAL,s=30,label='Flavour',marker='D');e.set(yticks=ii,yticklabels=[NAMES[t[2:]] for t in ts[:15]],xlabel='逐维连续MAE');e.invert_yaxis();e.legend(ncol=2);grid(e,'x');panel(e,'D','配对香气 / 风味维度误差')
    save(fig,'fig_08_q1_residual_diag')

def missingness():
    d=read('q1/missingness_stress_test.csv');g=d.groupby('extra_mask_fraction');s=g.agg(mae=('mae','mean'),sd=('mae','std'),qwk=('qwk','mean')).reset_index()
    fig=plt.figure(figsize=(12,7.8),layout='constrained');gs=fig.add_gridspec(2,2,width_ratios=[1.25,1]);a=fig.add_subplot(gs[:,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,1])
    x=s.extra_mask_fraction*100
    a.fill_between(x,s.mae-s.sd,s.mae+s.sd,color=TEAL,alpha=.13,label='折间 ±1 SD');a.plot(x,s.mae,'o-',c=TEAL,lw=2.4,label='5折均值')
    for fold,part in d.groupby('fold'):a.plot(part.extra_mask_fraction*100,part.mae,lw=.75,c=TEAL,alpha=.23)
    a.set(xlabel='验证输入额外随机遮蔽（%）',ylabel='连续MAE（Aroma / Flavour 30维）');a.legend(loc='upper left');grid(a);panel(a,'A','固定模型 · 嵌套随机缺失压力')
    m=d.pivot(index='fold',columns='extra_mask_fraction',values='mae');base=m[0];rel=m.sub(base,axis=0).div(base,axis=0)*100
    im=heat(b,rel,xlabels=[f'{v*100:g}%' for v in m.columns],ylabels=[f'折 {i+1}' for i in m.index],cmap=SEQ,vmin=0,vmax=max(10,rel.values.max()))
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):b.text(j,i,f'{rel.iloc[i,j]:.1f}',ha='center',va='center',fontsize=10,color='white' if rel.iloc[i,j]>rel.values.max()*.6 else INK)
    fig.colorbar(im,ax=b,label='MAE增幅（%）',shrink=.75);panel(b,'B','每折相对无遮蔽的误差变化')
    q=d.pivot(index='fold',columns='extra_mask_fraction',values='qwk');im2=heat(c,q,xlabels=[f'{v*100:g}%' for v in q.columns],ylabels=[f'折 {i+1}' for i in q.index],cmap=SEQ,vmin=0,vmax=max(.5,q.values.max()));fig.colorbar(im2,ax=c,label='宏平均QWK',shrink=.75);panel(c,'C','相同遮蔽下的等级区分度')
    save(fig,'fig_09_q1_missing_robust')
