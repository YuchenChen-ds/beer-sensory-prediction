"""Question 3: generation diagnostics and full-data transfer demonstration."""
from plot_common import *
from matplotlib.lines import Line2D

FINAL='strict_multistart_grade_guard'
Q3METHODS=['legacy_threshold_grade_guard','strict_shift','strict_shift_grade_guard',FINAL,'strict_multistart_soft_guard']
Q3NAMES=['阈值路径+等级守卫','严格均值迁移','均值迁移+等级守卫','多起点+严格守卫','多起点+连续软惩罚']
STYLES=['Tripel','Kriek','Lambic','Pils/Lager']

def pca_data():
    d,cs=raw();x=d[cs].to_numpy(float);med=np.nanmedian(x,axis=0);x=np.where(np.isfinite(x),x,med)
    mu=x.mean(axis=0);sd=x.std(axis=0);sd=np.where(sd>0,sd,1);z=(x-mu)/sd
    u,s,v=np.linalg.svd(z,full_matrices=False);v=v[:3]
    for row in v:
        if row[np.abs(row).argmax()]<0:row*=-1
    ev=(s[:3]**2)/(s**2).sum()
    def transform(df):
        a=df[cs].to_numpy(float);a=np.where(np.isfinite(a),a,med)
        return ((a-mu)/sd)@v.T
    return d,cs,transform,transform(d),ev

def mechanism():
    from diagram_layouts import q3 as draw
    draw()

def portraits():
    m=read('q3/final/style_portrait_mean.csv').set_index('style');ds=['A_malt_all','A_hops_all','A_esters_all','F_malt_all','F_hops_all','F_esters_all','acidity','bitternes','body']
    labels=['香气·麦芽','香气·酒花','香气·酯类','风味·麦芽','风味·酒花','风味·酯类','酸度','苦味','酒体']
    vals=m[['grade__'+t for t in ds]].to_numpy(float)
    with plt.rc_context({'font.size':9.5,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.titlesize':11.5}):
        # Use explicit panel positions so the four compact profiles fill the left
        # area evenly instead of leaving a large central gutter.
        fig=plt.figure(figsize=(13.4,7.3),layout=None)
        positions=[(.075,.555,.235,.365),(.385,.555,.235,.365),
                   (.075,.105,.235,.365),(.385,.105,.235,.365)]
        for i,style in enumerate(STYLES):
            ax=fig.add_axes(positions[i]);v=m.loc[style,['grade__'+t for t in ds]].to_numpy(float);yy=np.arange(len(ds))
            ax.hlines(yy,0,v,color=PALETTE[i],lw=2,alpha=.66,zorder=2);ax.scatter(v,yy,color=PALETTE[i],s=34,edgecolors='white',linewidths=.6,zorder=3)
            ax.set(yticks=yy,yticklabels=labels,xlim=(-.12,6.15),ylim=(len(ds)-.5,-.5),xlabel='预测相对等级（0–6）' if i>=2 else '')
            ax.set_xticks([0,2,4,6]);grid(ax,'x');panel(ax,chr(65+i),style)
        ax=fig.add_axes((.735,.105,.20,.815));im=heat(ax,vals,xlabels=labels,ylabels=m.index,cmap=SEQ,vmin=0,vmax=6)
        ax.tick_params(axis='x',rotation=42,labelsize=8.7);ax.tick_params(axis='y',labelsize=8.7);panel(ax,'E','22风格 · 每风格100条生成谱')
        fig.colorbar(im,ax=ax,shrink=.76,label='预测相对等级的风格均值',pad=.025)
    save(fig,'fig_16_q3_portraits')

def generated_3d():
    d,cs,tf,z,ev=pca_data();g=read('q3/final/generated_individual_spectra.csv');zg=tf(g)
    fig=plt.figure(figsize=(13.3,7.6),layout='constrained');gs=fig.add_gridspec(2,3,width_ratios=[1.25,1.25,1.15]);a=fig.add_subplot(gs[:,:2],projection='3d');b=fig.add_subplot(gs[0,2]);c=fig.add_subplot(gs[1,2])
    allshown=[]
    for i,style in enumerate(STYLES):
        real=z[d.tasting_category_fine==style];fake=zg[g['style']==style];allshown.extend([real,fake])
        a.scatter(*fake.T,c=PALETTE[i],s=12,alpha=.25,marker='x',linewidths=.6,depthshade=False)
        a.scatter(*real.T,c=PALETTE[i],s=45,alpha=.95,marker='o',edgecolors=INK,linewidths=.45,depthshade=False)
        b.scatter(fake[:,0],fake[:,1],c=PALETTE[i],s=12,alpha=.25,marker='x');b.scatter(real[:,0],real[:,1],c=PALETTE[i],s=28,edgecolors=INK,linewidths=.4)
        c.scatter(fake[:,0],fake[:,2],c=PALETTE[i],s=12,alpha=.25,marker='x');c.scatter(real[:,0],real[:,2],c=PALETTE[i],s=28,edgecolors=INK,linewidths=.4)
    labels=[f'PC{k+1}（{v*100:.1f}%）' for k,v in enumerate(ev)];a.set(xlabel=labels[0],ylabel=labels[1],zlabel=labels[2]);a.view_init(elev=22,azim=-52);a.tick_params(labelsize=9,pad=0);a.xaxis.labelpad=9;a.yaxis.labelpad=9;a.zaxis.labelpad=7
    a.set_title('A  真实酒款与条件生成谱',loc='left',fontsize=12,pad=14)
    b.set(xlabel=labels[0],ylabel=labels[1]);c.set(xlabel=labels[0],ylabel=labels[2]);panel(b,'B','PC1–PC2投影');panel(c,'C','PC1–PC3投影');grid(b);grid(c)
    handles=[Line2D([],[],c=PALETTE[i],marker='o',ls='',label=s) for i,s in enumerate(STYLES)]+[Line2D([],[],color=INK,marker='o',ls='',label='实测'),Line2D([],[],color=MUTED,marker='x',ls='',label='生成')]
    a.legend(handles=handles,loc='upper left',fontsize=9,ncol=2,bbox_to_anchor=(.01,.98))
    save(fig,'fig_17_q3_generated_3d')

def transfer_data():
    d,cs,tf,z,ev=pca_data();t=read('q3/final/transfer_selected_spectra.csv');src=t[t.kind=='source'].sort_values('beer');aft=t[t.kind=='transferred'].set_index('beer').loc[src.beer].reset_index()
    rows=read('q3/final/transfer_all_methods_per_source.csv');rows=rows[rows.method==FINAL].copy();rows['beer']=[d.iloc[int(i)].beer for i in rows.source_index];rows=rows.set_index('beer').loc[src.beer].reset_index()
    assert np.array_equal(rows.beer.to_numpy(),src.beer.to_numpy())
    return d,tf,z,ev,src,aft,rows

def transfer():
    d,tf,z,ev,src,aft,r=transfer_data();za,zb=tf(src),tf(aft);bg=z[d.tasting_category_fine=='Tripel']
    fig=plt.figure(figsize=(13.1,8),layout='constrained');gs=fig.add_gridspec(2,2,width_ratios=[1.25,1]);a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[:,1])
    for ax,k in [(a,1),(b,2)]:
        ax.scatter(bg[:,0],bg[:,k],s=45,color=PURPLE,alpha=.35,edgecolors='white',label='实测Tripel')
        for i,row in enumerate(r.itertuples()):
            if row.status=='skipped_missing_protected':ax.scatter(za[i,0],za[i,k],s=70,c=MUTED,marker='X',zorder=5)
            else:ax.annotate('',xy=(zb[i,0],zb[i,k]),xytext=(za[i,0],za[i,k]),arrowprops=dict(arrowstyle='->',color=TEAL,lw=1.3,alpha=.8),zorder=3)
        ax.scatter(za[:,0],za[:,k],s=42,facecolors='white',edgecolors=BLUE,linewidths=1.3,marker='o',label='迁移前',zorder=4)
        ok=r.chemical_fully_verified.to_numpy(bool);ax.scatter(zb[ok,0],zb[ok,k],s=42,c=TEAL,marker='D',label='迁移后',zorder=4)
        bad=~ok;ax.scatter(za[bad,0],za[bad,k],s=75,c=MUTED,marker='X',zorder=6,label='保护量缺失，保留')
        ax.set(xlabel=f'PC1（{ev[0]*100:.1f}%）',ylabel=f'PC{k+1}（{ev[k]*100:.1f}%）');grid(ax)
    panel(a,'A','源酒与迁移结果 · 端点配对');panel(b,'B','同一结果的另一投影');a.legend(fontsize=8.5,ncol=2,loc='best')
    yy=np.arange(len(r));c.hlines(yy,np.minimum(r.target_distance_before,r.target_distance_after),np.maximum(r.target_distance_before,r.target_distance_after),color=LIGHT,lw=4)
    c.scatter(r.target_distance_before,yy,s=40,facecolors='white',edgecolors=BLUE,label='迁移前',zorder=3);c.scatter(r.target_distance_after,yy,s=40,c=TEAL,marker='D',label='迁移后',zorder=3)
    for i in np.flatnonzero(~r.chemical_fully_verified.to_numpy(bool)):c.scatter(r.target_distance_after.iloc[i],i,s=75,c=MUTED,marker='X',zorder=4)
    c.set(yticks=yy,yticklabels=['beer '+str(int(x)) for x in r.beer],xlabel='全维标准化空间的目标近邻距离');c.invert_yaxis();grid(c,'x');c.legend(loc='lower right');panel(c,'C','11款全量迁移演示（非独立测试）')
    save(fig,'fig_18_q3_transfer')

def constraints():
    q=read('q3/final/transfer_constraint_details.csv');q=q[q.method==FINAL];rawdf,cs=raw();chem=q[q.kind=='chemical'];sens=q[q.kind=='predicted_sensory'];idx=sorted(q.source_index.unique());cn=list(chem.dimension.unique());sn=list(sens.dimension.unique())
    a0=chem.pivot(index='source_index',columns='dimension',values='before').reindex(index=idx,columns=cn);a1=chem.pivot(index='source_index',columns='dimension',values='after').reindex(index=idx,columns=cn)
    delta=(a1-a0)/rawdf[cn].std(ddof=0).to_numpy();sdiff=(sens.pivot(index='source_index',columns='dimension',values='grade_after')-sens.pivot(index='source_index',columns='dimension',values='grade_before')).reindex(index=idx,columns=sn)
    labels=['beer '+str(int(rawdf.iloc[int(i)].beer)) for i in idx]
    fig,(a,b)=plt.subplots(1,2,figsize=(12.8,7.3),layout='constrained');cmap=DIV.with_extremes(bad='#AEB7BE');v=max(.1,float(np.nanmax(np.abs(delta))));im=heat(a,np.ma.masked_invalid(delta),[compound(n,20) for n in cn],labels,cmap=cmap,vmin=-v,vmax=v)
    a.tick_params(axis='x',rotation=30);panel(a,'A','保护化学量变化 / 实测标准差');fig.colorbar(im,ax=a,shrink=.62,label='迁移后 − 前（标准化变化）')
    im2=heat(b,np.ma.masked_invalid(sdiff),[name(n) for n in sn],None,cmap=cmap,vmin=-6,vmax=6);b.tick_params(axis='x',rotation=30);b.set_yticks(range(len(labels)),labels);panel(b,'B','预测缺陷相对等级变化');fig.colorbar(im2,ax=b,shrink=.62,label='迁移后等级 − 前等级')
    for ax,arr in [(a,delta.to_numpy()),(b,sdiff.to_numpy())]:
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                text='NA' if not np.isfinite(arr[i,j]) else (f'{arr[i,j]:.2f}' if ax is a else f'{arr[i,j]:.0f}')
                ax.text(j,i,text,ha='center',va='center',fontsize=9,color=INK if not np.isfinite(arr[i,j]) or abs(arr[i,j])<(.65*v if ax is a else 4) else 'white')
    save(fig,'fig_19_q3_constraints')

def transfer_methods():
    d=read('q3/final/transfer_all_methods_per_source.csv');r,cs=raw();g=d.groupby('method').agg(gain=('target_distance_gain','mean'),move=('displacement_rms','mean'),chem_rises=('chemical_rises','sum'),grade_rises=('predicted_grade_rises','sum')).reindex(Q3METHODS)
    fig=plt.figure(figsize=(13,8.4),layout='constrained');gs=fig.add_gridspec(2,2,width_ratios=[1,1.3]);a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[:,1]);marks=['o','s','^','D','P']
    for i,row in enumerate(g.itertuples()):a.scatter(row.move,row.gain*100,s=105,c=PALETTE[i],marker=marks[i],label=Q3NAMES[i],edgecolors='white',linewidths=.6)
    a.set(xlabel='标准化改动RMS（11款均值）',ylabel='目标近邻距离改善（%）');grid(a);panel(a,'A','改变幅度与目标靠近程度');a.legend(fontsize=8.5,loc='best')
    yy=np.arange(len(g));b.scatter(g.chem_rises,yy,marker='o',s=55,c=CORAL,label='化学量上升次数');b.scatter(g.grade_rises,yy,marker='D',s=42,facecolors='none',edgecolors=PURPLE,label='等级上升次数');b.set(yticks=yy,yticklabels=Q3NAMES,xlabel='记录的上升次数（越少越好）');b.tick_params(axis='y',labelsize=9);grid(b,'x');b.legend(fontsize=9,loc='lower right');panel(b,'B','约束核验分项计数')
    pivot=d.pivot(index='source_index',columns='method',values='target_distance_gain').reindex(columns=Q3METHODS);labels=['beer '+str(int(r.iloc[int(i)].beer)) for i in pivot.index];vals=pivot.to_numpy()*100;lim=max(10,float(np.nanmax(np.abs(vals))));im=heat(c,vals,[str(i+1) for i in range(5)],labels,cmap=DIV,vmin=-lim,vmax=lim)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):c.text(j,i,f'{vals[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if abs(vals[i,j])>lim*.63 else INK)
    c.set_xlabel('方法序号（与左侧图例顺序一致）');panel(c,'C','逐源酒改善（%，缺失保护酒保留）');fig.colorbar(im,ax=c,shrink=.7,label='相对迁移前的目标距离改善（%）')
    save(fig,'fig_20_q3_transfer_methods')

def generation_methods():
    """Redesigned 2026-10-29; preserve the existing run_all entry point."""
    from fig_21_q3_generation_methods import draw
    draw()

def novelty():
    d=read('q3/final/generation_per_style_distance_audit.csv').sort_values('n_real');f=read('q3/final/generation_fullfit_diagnostics_NOT_HOLDOUT.csv').set_index('style').loc[d['style']]
    fig=plt.figure(figsize=(13.1,8.8),layout='constrained');gs=fig.add_gridspec(2,2,width_ratios=[1.3,1]);a=fig.add_subplot(gs[:,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,1]);yy=np.arange(len(d))
    a.hlines(yy,np.minimum(d.nearest_training_median,d.real_loo_median),np.maximum(d.nearest_training_median,d.real_loo_median),color=LIGHT,lw=3);a.scatter(d.real_loo_median,yy,c=BLUE,s=35,label='真实酒款留一最近邻');a.scatter(d.nearest_training_median,yy,c=TEAL,s=35,marker='D',label='生成谱到真实酒款')
    a.set(yticks=yy,yticklabels=[f'{s} (n={n})' for s,n in zip(d['style'],d.n_real)],xlabel='标准化全维最近邻距离中位数');a.invert_yaxis();a.tick_params(axis='y',labelsize=9);grid(a,'x');a.legend(fontsize=9,loc='lower right');panel(a,'A','22风格 · 全量拟合的接近度诊断')
    b.scatter(d.n_real,d.generated_below_real_loo_q01*100,c=GOLD,s=45,edgecolors=INK,linewidths=.4);b.set(xlabel='每风格真实样本数',ylabel='低于真实留一1%分位的生成谱（%）');grid(b);panel(b,'B','近邻阈值筛查（不等同复制率）')
    rates=f[['knn5_target_rate','logistic_target_rate','extra_trees_target_rate']].to_numpy().T*100;im=heat(c,rates,None,['kNN','Logistic','ExtraTrees'],cmap=SEQ,vmin=0,vmax=100);c.set_xticks([0,5,10,15,21],[str(i) for i in [1,6,11,16,22]]);c.set_xlabel('风格序号（同左侧顺序）');fig.colorbar(im,ax=c,shrink=.75,label='判回目标风格的比例（%）');panel(c,'C','样本内风格一致性 · 非泛化准确率')
    save(fig,'fig_22_q3_novelty')
