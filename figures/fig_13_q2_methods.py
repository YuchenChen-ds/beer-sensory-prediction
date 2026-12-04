
from plot_common import *
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

NAMES={'pearson':'Pearson Top-3','spearman_graph':'Spearman + 图',
       'shap_original':'TreeSHAP（基准）','spearman':'Spearman',
       'fusion_regularized_graph':'正则融合 + 图','fusion_regularized':'正则融合',
       'fusion_original':'三法融合基线','shap_regularized':'正则TreeSHAP'}

def draw():
    data=read('comparison/q2_methods.csv').sort_values('primary_nmse').reset_index(drop=True)
    with plt.rc_context({'font.size':10.8,'axes.titlesize':11.8,'ytick.labelsize':10.3}):
        fig,(a,b)=plt.subplots(1,2,figsize=(12.8,5.0),gridspec_kw={'width_ratios':[1.18,1],'wspace':.10},layout='constrained')
        yy=np.arange(len(data));cs=[TEAL if m=='pearson' else CORAL if m=='fusion_original' else '#A6B1C7' for m in data.method]
        a.barh(yy,data.primary_nmse,color=cs,height=.60,zorder=3)
        baseline=float(data.loc[data.method=='fusion_original','primary_nmse'].iloc[0])
        a.axvline(baseline,color=CORAL,ls='--',lw=1.1,zorder=4)
        for i,row in enumerate(data.itertuples()):a.text(row.primary_nmse+.014,i,f'{row.primary_nmse:.4f}',va='center',fontsize=10)
        a.set(yticks=yy,yticklabels=[NAMES[x] for x in data.method],xlim=(0,1.075),ylim=(len(data)-.40,-.70),xlabel='Top-3验证NMSE ↓')
        a.xaxis.set_major_locator(MultipleLocator(.2));grid(a,'x');panel(a,'A','统一验证 · 8种关联与归因方法')
        b.axvline(0,color=MUTED,ls='--',lw=1)
        for i,row in enumerate(data.itertuples()):
            color=cs[i];delta=row.original_minus_candidate_nmse
            b.errorbar(delta,i,xerr=np.array([[max(0,delta-row.ci95_low)],[max(0,row.ci95_high-delta)]]),fmt='D',
                markersize=6,color=color,elinewidth=2.4,capsize=4,zorder=3)
        b.set(yticks=yy,yticklabels=[],ylim=a.get_ylim(),xlim=(-.165,.085),xlabel='三法融合基线 − 候选方法 NMSE')
        b.tick_params(axis='y',length=0);b.xaxis.set_major_locator(MultipleLocator(.05));grid(b,'x');panel(b,'B','配对差值与95%Bootstrap区间')
        hs=[Line2D([],[],marker='s',ls='',color=TEAL,label='采用方案'),Line2D([],[],marker='s',ls='',color=CORAL,label='融合基线')]
        fig.legend(handles=hs,loc='outside lower center',ncol=2,fontsize=10)
        save(fig,'fig_13_q2_methods')

if __name__=='__main__':draw()
