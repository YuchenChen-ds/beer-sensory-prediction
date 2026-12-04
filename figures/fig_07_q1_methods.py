
from plot_common import *
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D

LABELS = {'extra_trees':'ExtraTrees','original_ensemble':'LightGBM–HGB集成',
          'lgb_original':'LightGBM','ridge':'Ridge','hgb_smooth':'HGB（平滑）',
          'hgb_original':'HGB','ordinal_hgb':'有序HGB'}

def label(key):
    if '__' not in key:return '中位数基线' if key=='median_baseline' else key
    model,readout=key.split('__')
    return LABELS.get(model,model)+' · '+{'dm':'分布匹配','direct':'直接切点',
        'median':'中位等级','rounded_mean':'均值取整'}.get(readout,readout)

def draw():
    dev=read('comparison/q1_development.csv').sort_values('qwk',ascending=False).reset_index(drop=True)
    hold=js('comparison/q1_holdout.json')
    with plt.rc_context({'font.size':10.4,'axes.labelsize':10.5,'ytick.labelsize':9.4,
                         'axes.titlesize':11.7}):
        # Fixed axes reserve explicit, non-overlapping bands for each caption.
        fig=plt.figure(figsize=(12.8,6.7))
        a=fig.add_axes([.205,.11,.400,.81])
        b=fig.add_axes([.720,.73,.255,.19])
        c=fig.add_axes([.720,.42,.255,.18])
        d=fig.add_axes([.720,.11,.255,.20])
        yy=np.arange(len(dev));cs=[TEAL if m=='extra_trees__dm' else CORAL if m=='original_ensemble__dm' else '#A4AFC4' for m in dev.method]
        a.barh(yy,dev.qwk,height=.66,color=cs,edgecolor='white',linewidth=.6,zorder=3)
        for i,row in enumerate(dev.itertuples()):a.text(row.qwk+.006,i,f'{row.qwk:.4f}',va='center',fontsize=9.2,color=INK)
        a.set(yticks=yy,yticklabels=[label(m) for m in dev.method],xlabel='开发集4折 · 宏平均QWK ↑',xlim=(0,max(.45,float(dev.qwk.max())+.06)),ylim=(len(dev)-.45,-.65))
        a.xaxis.set_major_locator(MultipleLocator(.1));grid(a,'x')
        panel(a,'A',f'{len(dev)}种模型与读出组合')
        keys=['extra_trees__dm','original_ensemble__dm']
        metrics=[hold[k]['metrics']['aroma_flavour30'] for k in keys]
        vals=[v['qwk'] for v in metrics]
        b.barh([0,1],vals,height=.43,color=[TEAL,CORAL],zorder=3)
        for i,v in enumerate(vals):b.text(v+.008,i,f'{v:.4f}',va='center',fontweight='bold',fontsize=11)
        b.set(yticks=[0,1],yticklabels=['ExtraTrees','LightGBM–HGB集成'],xlim=(0,.53),ylim=(1.6,-.6))
        b.xaxis.set_major_locator(MultipleLocator(.1));grid(b,'x');panel(b,'B','留出集 · 30维QWK ↑')
        c.set_xlim(0,1);c.set_ylim(0,1);c.axis('off');panel(c,'C','同一留出的连续预测指标')
        xpos=[.31,.59,.88]
        for x,t in zip(xpos,['MAE ↓','RMSE ↓','Spearman ↑']):c.text(x,.82,t,ha='center',va='center',fontsize=10,color=MUTED)
        for ri,(model,metric,col) in enumerate(zip(['ExtraTrees','LGB–HGB'],metrics,[TEAL,CORAL])):
            y=.53-ri*.34;c.text(0,y,model,ha='left',va='center',fontsize=9.5,color=col)
            for x,k in zip(xpos,['mae','rmse','spearman']):c.text(x,y,f'{metric[k]:.4f}',ha='center',va='center',fontsize=11)
        c.plot([0,1],[.69,.69],c=LIGHT,lw=1)
        diff=hold['paired_qwk_difference'];lo,hi=diff['ci95'];delta=diff['mean_delta']
        d.axvline(0,color=MUTED,ls='--',lw=1)
        d.errorbar(delta,0,xerr=np.array([[delta-lo],[hi-delta]]),fmt='D',color=TEAL,markersize=7,elinewidth=3,capsize=6,zorder=4)
        d.text(delta,.45,f'ΔQWK = {delta:.4f}',ha='center',va='center',fontsize=11,fontweight='bold')
        d.text(delta,-.43,f'95% CI  [{lo:.4f}, {hi:.4f}]',ha='center',va='center',fontsize=10)
        d.set(yticks=[],ylim=(-.86,.86),xlim=(-.02,.14),xlabel='ExtraTrees − LightGBM–HGB集成')
        grid(d,'x');panel(d,'D',f'酒款配对Bootstrap · {diff["B"]}次')
        save(fig,'fig_07_q1_methods')

if __name__=='__main__':draw()
