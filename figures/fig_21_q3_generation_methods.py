
from plot_common import *
from matplotlib.lines import Line2D

NAMES={'pooled_gaussian_k30':'共享收缩高斯 k=30','pooled_gaussian_k10':'共享收缩高斯 k=10',
       'legacy_gaussian':'逐风格收缩高斯','smoothed_bootstrap_h030':'平滑Bootstrap h=0.30',
       'smoothed_bootstrap_h015':'平滑Bootstrap h=0.15','copula_k10':'Gaussian Copula k=10','copula_k30':'Gaussian Copula k=30'}

def draw():
    dev=read('comparison/q3_generation_development.csv').sort_values('mean_relative_energy_change_pct').reset_index(drop=True)
    hold=read('comparison/q3_generation_holdout.csv').set_index('method')
    interval=js('comparison/q3_generation_interval.json')
    values=np.column_stack([np.array([[float(x) for x in str(s).split(';')] for s in dev.split_changes_pct]),dev.mean_relative_energy_change_pct])
    lim=float(np.max(np.abs(values)));norm=colors.TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
    with plt.rc_context({'font.size':10.5,'axes.titlesize':11.6,'ytick.labelsize':10.1}):
        # Explicit bands avoid layout collapse with three compact forest panels.
        fig=plt.figure(figsize=(12.8,6.15))
        a=fig.add_axes([.230,.215,.370,.690])
        colorax=fig.add_axes([.230,.110,.370,.027])
        b=fig.add_axes([.690,.765,.285,.135])
        c=fig.add_axes([.690,.505,.285,.135])
        d=fig.add_axes([.690,.215,.285,.175])
        im=a.imshow(values,cmap=DIV,norm=norm,aspect='auto')
        a.set(xticks=range(4),xticklabels=['分割1','分割2','分割3','均值'],yticks=range(len(dev)),yticklabels=[NAMES[m] for m in dev.method])
        a.set_xticks(np.arange(-.5,4,1),minor=True);a.set_yticks(np.arange(-.5,len(dev),1),minor=True)
        a.grid(which='minor',color='white',linewidth=2);a.tick_params(which='both',length=0)
        for i in range(values.shape[0]):
            for j in range(4):a.text(j,i,f'{values[i,j]:+.2f}%',ha='center',va='center',fontsize=10.3,color='white' if abs(values[i,j])>lim*.65 else INK,fontweight='bold' if j==3 else 'normal')
        a.axvline(2.5,c='white',lw=3.2)
        idx=int(np.flatnonzero(dev.method.to_numpy()=='legacy_gaussian')[0])
        a.add_patch(plt.Rectangle((-.48,idx-.47),3.96,.94,fill=False,edgecolor=INK,linewidth=1.3))
        panel(a,'A','开发集Energy Score相对变化 · 7种生成器')
        fig.colorbar(im,cax=colorax,orientation='horizontal',label='相对逐风格生成器的变化（%，越低越好）')
        keys=['legacy_gaussian','pooled_gaussian_k30'];colors_=[TEAL,PURPLE]
        for ax,col,letter,title in [(b,'energy_score','B','留出集 · Energy Score ↓'),(c,'crps','C','留出集 · CRPS ↓')]:
            vv=np.array([hold.loc[k,col] for k in keys]);lo=float(vv.min());hi=float(vv.max());pad=max((hi-lo)*.60,.002)
            ax.plot(vv,[0,0],c=LIGHT,lw=5,zorder=1)
            for i,(v,color) in enumerate(zip(vv,colors_)):
                ax.scatter(v,0,s=76,c=color,marker='o' if i==0 else 'D',edgecolors='white',lw=.7,zorder=4)
                ax.annotate(f'{v:.4f}',(v,0),xytext=(0,14 if i==0 else -22),textcoords='offset points',ha='center',fontsize=11,color=color,fontweight='bold')
            ax.set(xlim=(lo-pad,hi+pad),yticks=[],ylim=(-.55,.6))
            grid(ax,'x');panel(ax,letter,title)
        lo,hi=interval['ci95'];delta=interval['selected_minus_baseline']
        d.axvline(0,color=MUTED,ls='--',lw=1)
        d.errorbar(delta,0,xerr=np.array([[delta-lo],[hi-delta]]),fmt='D',color=PURPLE,markersize=7,elinewidth=3,capsize=6,zorder=3)
        d.text(delta,.43,f'ΔES = {delta:.4f}',ha='center',va='center',fontsize=11,fontweight='bold')
        d.text(delta,-.43,f'95% CI  [{lo:.4f}, {hi:.4f}]',ha='center',va='center',fontsize=10)
        d.set(yticks=[],ylim=(-.85,.85),xlim=(lo-.002,hi+.002),xlabel='共享k30 − 逐风格 · Energy Score')
        grid(d,'x');panel(d,'D',f'{interval["n_units"]}风格配对Bootstrap')
        handles=[Line2D([],[],marker='o',ls='',color=TEAL,label='逐风格收缩高斯'),Line2D([],[],marker='D',ls='',color=PURPLE,label='共享收缩高斯 k=30')]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.61,.002),ncol=2,fontsize=9.8)
        save(fig,'fig_21_q3_generation_methods')

if __name__=='__main__':draw()
