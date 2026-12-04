
from plot_common import *
import textwrap

TARGETS=['dms','diacetyl','X4vg','t2n','metallic','stale_hops','acidity','alcohol']
FREQ=colors.LinearSegmentedColormap.from_list('frequency_purple',['#F7F4FB','#D8D0E9','#7565AA','#493B75'])
DISPLAY={'protein.g.L.':'protein (g/L)','color.EBC.':'color (EBC)','lactic_acid.mg.L.':'lactic acid (mg/L)',
         'X.E..ortho.methoxy.cinnamaldehyde':'(E)-ortho-methoxy-cinnamaldehyde','X4VG':'4VG'}

def draw():
    data=read('q2/top3_evidence.csv')
    with plt.rc_context({'font.size':10.5,'axes.titlesize':11.5}):
        fig=plt.figure(figsize=(12.8,7.45),layout='constrained')
        gs=fig.add_gridspec(2,2,height_ratios=[1,.075],wspace=.13,hspace=.035)
        for side in range(2):
            ax=fig.add_subplot(gs[0,side]);ax.set(xlim=(0,1),ylim=(16.65,0));ax.axis('off')
            ax.text(.015,.23,'感官维度 / Top-3因素',va='center',fontweight='bold',fontsize=11)
            ax.text(.694,.23,'Pearson r',ha='center',va='center',fontweight='bold',fontsize=10.5)
            ax.text(.900,.23,'入选频率',ha='center',va='center',fontweight='bold',fontsize=10.5)
            ax.plot([.01,.995],[.65,.65],c=INK,lw=.9)
            targets=TARGETS[side*4:side*4+4]
            for group,t in enumerate(targets):
                top=.93+group*3.85
                ax.text(.017,top,name(t),fontweight='bold',color=INK,fontsize=11.2,va='center')
                ax.plot([.16,.99],[top,top],color=LIGHT,lw=.8)
                part=data[data.dimension==t].sort_values('rank')
                assert len(part)==3
                for k,row in enumerate(part.itertuples()):
                    y=top+.74+k*.91;r=float(row.pearson_signed);f=float(row.bootstrap_selection_frequency)
                    s=DISPLAY.get(row.compound,row.compound)
                    s='\n'.join(textwrap.wrap(s,width=31,break_long_words=True,break_on_hyphens=True))
                    ax.text(.023,y,str(int(row.rank)),fontsize=9.2,color=MUTED,va='center')
                    ax.text(.071,y,s,fontsize=9.4,va='center',linespacing=1.05)
                    ax.add_patch(plt.Rectangle((.605,y-.34),.18,.68,facecolor=DIV((r+1)/2),edgecolor='white',linewidth=.8))
                    ax.add_patch(plt.Rectangle((.810,y-.34),.18,.68,facecolor=FREQ(f),edgecolor='white',linewidth=.8))
                    ax.text(.695,y,f'{r:+.3f}',ha='center',va='center',fontsize=10.4,color='white' if abs(r)>.64 else INK)
                    ax.text(.900,y,f'{f:.3f}',ha='center',va='center',fontsize=10.4,color='white' if f>.66 else INK)
        ca=fig.add_subplot(gs[1,0]);cb=fig.add_subplot(gs[1,1])
        fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(-1,1),cmap=DIV),cax=ca,orientation='horizontal',label='带符号Pearson相关',ticks=[-1,-.5,0,.5,1])
        fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,1),cmap=FREQ),cax=cb,orientation='horizontal',label='500次Bootstrap入选频率',ticks=[0,.25,.5,.75,1])
        save(fig,'fig_11_q2_top3_evidence')

if __name__=='__main__':draw()
