from plot_common import *
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

def roadmap():
    from diagram_layouts import roadmap as draw
    draw()

def eda():
    d,cols=raw(); x=d[cols]; miss=x.isna().sum().sort_values(ascending=False); miss=miss[miss>0]
    fig=plt.figure(figsize=(12,8.2),layout='constrained');gs=fig.add_gridspec(2,2,width_ratios=[1.25,1])
    a=fig.add_subplot(gs[0,0]); m=x[miss.index].isna().to_numpy().T
    heat(a,m,xlabels=None,ylabels=[compound(c) for c in miss.index],cmap=colors.ListedColormap(['#F0F5F6',CORAL]),vmin=0,vmax=1)
    a.set_xlabel('样本顺序（全部250款）');panel(a,'A','真实缺失位置')
    b=fig.add_subplot(gs[0,1]); yy=np.arange(len(miss));b.hlines(yy,0,miss.values/len(x)*100,color=LIGHT,lw=5)
    b.scatter(miss.values/len(x)*100,yy,s=65,c=CORAL,zorder=3)
    b.set(yticks=yy,yticklabels=[compound(c,19) for c in miss.index],xlabel='列缺失率（%）');b.invert_yaxis();grid(b,'x');panel(b,'B','缺失集中于少数特征')
    c=fig.add_subplot(gs[1,0]); groups=[('挥发物',['ethyl_acetate','DMS','X4VG']),('理化量',['pH','ethanol..v.v.','iron'])]
    use=[n for _,ns in groups for n in ns if n in x]
    for i,n in enumerate(use):
        v=x[n].dropna(); c.scatter(v,np.full(len(v),i)+np.random.default_rng(42+i).normal(0,.07,len(v)),s=9,alpha=.24,color=PALETTE[i%6],rasterized=True)
        c.plot(np.quantile(v,[.25,.75]),[i,i],color=PALETTE[i%6],lw=4,solid_capstyle='round');c.plot(v.median(),i,'o',mfc='white',mec=INK,ms=5)
    c.axvline(0,color=MUTED,lw=.8,ls='--');c.set(yticks=range(len(use)),yticklabels=[compound(n) for n in use],xlabel='附件原有数值坐标（不同特征不统一物理单位）');panel(c,'C','保留负值与混合测量尺度')
    e=fig.add_subplot(gs[1,1]); counts=d.tasting_category_fine.value_counts().sort_values(); y=np.arange(len(counts))
    e.hlines(y,0,counts,color=LIGHT,lw=3);e.scatter(counts,y,c=[TEAL if v>=10 else GOLD for v in counts],s=30)
    e.set(yticks=y,yticklabels=counts.index,xlabel='每种风格实测酒款数');e.tick_params(axis='y',labelsize=8);e.axvline(10,color=GOLD,ls='--',lw=.9);grid(e,'x');panel(e,'D','风格样本不均衡')
    save(fig,'fig_02_eda_missing_dist')

def clustered(stem,chemical):
    if chemical:
        d,cols=raw(); mat=d[cols].corr().to_numpy(); labels=cols; title='化学特征的描述性Pearson相关'
    else:
        d,cols=sensory();mat=d[cols].corr().to_numpy();labels=[name(c) for c in cols];title='真实连续感官标签相关'
    mat=np.nan_to_num(mat);dist=np.clip(1-mat,0,2);np.fill_diagonal(dist,0)
    z=linkage(squareform(dist,checks=False),method='average'); order=leaves_list(z); a=mat[np.ix_(order,order)]
    fig=plt.figure(figsize=(11.5,8.2 if chemical else 10.2),layout='constrained');gs=fig.add_gridspec(1,2,width_ratios=[3.2,1.1]); ax=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1])
    im=heat(ax,a,cmap=DIV,vmin=-1,vmax=1);panel(ax,'A',title)
    if chemical:
        ax.set(xlabel='聚类后的231项输入',ylabel='聚类后的231项输入');ax.set_xticks([]);ax.set_yticks([])
    else:
        ax.set_yticks(range(len(cols)),[labels[k] for k in order],fontsize=9.2);ax.set_xticks([0,10,20,30,40,49],[str(v+1) for v in [0,10,20,30,40,49]]);ax.set_xlabel('聚类后维度序号')
    fig.colorbar(im,ax=ax,shrink=.7,label='Pearson r',pad=.025)
    vals=mat[np.triu_indices(len(mat),1)];b.hist(vals,bins=np.linspace(-1,1,41),orientation='horizontal',color=TEAL,alpha=.75,edgecolor='white',lw=.3)
    b.axhline(0,color=MUTED,ls='--',lw=1); b.set(ylabel='Pearson r',xlabel='特征对数' if chemical else '维度对数',ylim=(-1,1));grid(b,'x');panel(b,'B','全部非重复变量对')
    save(fig,stem)

def chemical_corr(): clustered('fig_03_compound_corr_cluster',True)
def sensory_corr(): clustered('fig_04_sensory_corr_heatmap',False)

def q1_mechanism():
    from diagram_layouts import q1 as draw
    draw()
