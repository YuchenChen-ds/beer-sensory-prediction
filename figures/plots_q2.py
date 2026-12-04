"""Question 2: association, official graph and full-procedure bootstrap."""
from plot_common import *
import networkx as nx
from matplotlib.lines import Line2D

DEFECTS=['dms','diacetyl','X4vg','t2n','metallic','stale_hops']
METHOD_NAMES={'pearson':'Pearson Top-3','spearman_graph':'Spearman + 图',
 'shap_original':'TreeSHAP（基准）','spearman':'Spearman',
 'fusion_regularized_graph':'正则融合 + 图','fusion_regularized':'正则融合',
 'fusion_original':'三法融合基线','shap_regularized':'正则TreeSHAP'}

def network():
    """Redesigned 2026-10-29; preserve the existing run_all entry point."""
    from fig_10_q2_network import draw
    draw()

def evidence():
    """Redesigned 2026-10-29; preserve the existing run_all entry point."""
    from fig_11_q2_top3_evidence import draw
    draw()

def stability():
    d=read('q2/factor_vs_module_stability.csv');a219=read('q2/analytes219/factor_vs_module_stability.csv').set_index('dimension').loc[d.dimension]
    fig,axs=plt.subplots(1,3,figsize=(13.1,5.8),layout='constrained');a,b,c=axs
    rng=np.random.default_rng(42);jit=rng.uniform(-.08,.08,len(d))
    for i,r in enumerate(d.itertuples()):a.plot([0+jit[i],1+jit[i]],[r.factor_jaccard,r.module_jaccard],c=LIGHT,lw=.8,zorder=0)
    a.scatter(jit,d.factor_jaccard,s=25,c=TEAL,alpha=.7);a.scatter(1+jit,d.module_jaccard,s=25,c=PURPLE,marker='D',alpha=.7)
    for x,col in [(0,'factor_jaccard'),(1,'module_jaccard')]:a.plot([x-.18,x+.18],[d[col].median()]*2,c=INK,lw=2.5)
    a.set(xticks=[0,1],xticklabels=['因素集合','社群集合'],ylabel='与全量参考集合的Jaccard',ylim=(0,1.04));grid(a);panel(a,'A','50维 · 不同粒度的集合重合')
    b.scatter(d.factor_frequency,d.module_recall,c=BLUE,s=30,alpha=.6,edgecolors='white',linewidths=.3)
    for r in d[d.dimension.isin(DEFECTS)].itertuples():b.annotate(name(r.dimension),(r.factor_frequency,r.module_recall),xytext=(4,4),textcoords='offset points',fontsize=8.5)
    b.set(xlabel='3个正式因素的平均入选频率',ylabel='参考社群的平均召回率',xlim=(0,1.04),ylim=(0,1.04));grid(b);panel(b,'B','指标分母不同，分别解释')
    lo,hi=0,1;c.plot([lo,hi],[lo,hi],ls='--',c=MUTED,lw=1);c.scatter(d.factor_jaccard,a219.factor_jaccard,s=35,c=CORAL,alpha=.7,marker='o')
    c.set(xlabel='231项因素池 · Jaccard',ylabel='219项分析物池 · Jaccard',xlim=(0,1),ylim=(0,1));grid(c);panel(c,'C','同一指标的因素池敏感性')
    save(fig,'fig_12_q2_stability')

def methods():
    """Redesigned 2026-10-29; preserve the existing run_all entry point."""
    from fig_13_q2_methods import draw
    draw()

def mechanism():
    from diagram_layouts import q2 as draw
    draw()
