"""Shared visual grammar and read-only data loading; no model training here."""
from pathlib import Path
import os, json
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / '结果'
PALETTE = ['#157F83','#D45D58','#7565AA','#C18B25','#346FA1','#A24973']
TEAL,CORAL,PURPLE,GOLD,BLUE,ROSE = PALETTE
INK='#243647'; MUTED='#647687'; LIGHT='#E4EBF0'
DIV=colors.LinearSegmentedColormap.from_list('coral_ice_teal',[CORAL,'#FCFCFB',TEAL])
SEQ=colors.LinearSegmentedColormap.from_list('ice_teal',['#F1F7F6','#9ECAC6',TEAL,'#154F60'])
fonts={f.name for f in font_manager.fontManager.ttflist}
FONT=next((x for x in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','Arial Unicode MS'] if x in fonts),'DejaVu Sans')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':[FONT,'DejaVu Sans'],
    'font.size':11,'axes.labelsize':11,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
    'axes.titlesize':12,'axes.titleweight':'bold','text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#B9C6CF',
    'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,
    'grid.color':LIGHT,'grid.linewidth':.65,'legend.frameon':False,
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
    'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':False})

def source(rel):
    if rel.startswith('raw/'):
        return ROOT.parent/'data'/rel[4:]
    mapping={
        'comparison/q1_development.csv':'方法对比/q1/绘图开发集.csv',
        'comparison/q1_holdout.json':'方法对比/q1/locked_test_results.json',
        'comparison/q2_methods.csv':'方法对比/q2/绘图方法对比.csv',
        'comparison/q3_generation_development.csv':'q3/generation_development_relative_summary.csv',
        'comparison/q3_generation_holdout.csv':'q3/generation_test_summary.csv',
        'comparison/q3_generation_interval.json':'q3/generation_test_paired_interval.json'}
    return DATA/mapping.get(rel,rel)

def read(rel): return pd.read_csv(source(rel))
def js(rel): return json.loads(source(rel).read_text(encoding='utf-8'))
def raw():
    d=read('raw/1.csv'); cols=[c for c in d if c not in ['beer','beer_id','tasting_category_fine']]
    return d, cols
def sensory():
    r,_=raw(); y=read('raw/4.csv').set_index('beer').loc[r.beer].reset_index()
    return y,[c for c in y if c not in ['beer','beer_id','tasting_category_fine']]
def oof():
    d=read('q1/problem1_oof_predictions.csv')
    ts=[c[len('true_continuous__'):] for c in d if c.startswith('true_continuous__')]
    return d,ts
def main30(ts): return [c for c in ts if c.startswith(('A_','F_'))]
NAMES={'malt_all':'麦芽整体','malt_grain':'谷物','malt_bread':'面包','malt_cara':'焦糖','malt_burn':'烘烤',
 'hops_all':'酒花整体','hops_citrus':'柑橘','hops_tropical':'热带水果','hops_noble':'草本','hops_woody':'木质',
 'esters_all':'酯香整体','esters_ethac':'乙酸乙酯','esters_isoaa':'香蕉','esters_flower':'花香','esters_fruity':'果香',
 'acidity':'酸度','bitternes':'苦味','sweetness':'甜味','X4vg':'4VG','diacetyl':'双乙酰','dms':'DMS',
 'metallic':'金属感','stale_hops':'陈酒花','t2n':'纸板味','orange':'橙香','coriander':'芫荽','clove':'丁香',
 'lactic':'乳酸','acetic':'乙酸','barnyard':'马厩味','alcohol':'酒精感','aftertaste':'余味','body':'酒体','co2':'碳酸感','overall':'总体'}
def name(t):
    if t.startswith(('A_','F_')): return ('香气·' if t.startswith('A_') else '风味·')+NAMES.get(t[2:],t[2:])
    return NAMES.get(t,t)
COMPOUNDS={'X2.3.butanedione':'2,3-butanedione','ethanol..v.v.':'Ethanol',
 'X4VG':'4VG','trans2nonenal':'trans-2-nonenal','X2.nonene.1.ol':'2-nonen-1-ol'}
def compound(c,limit=25):
    s=COMPOUNDS.get(c,c).replace('_',' ').replace('.mg.L.','').replace('.g.L.','')
    return s if len(s)<=limit else s[:limit-1]+'…'
def panel(ax, letter, title): ax.set_title(f'{letter}  {title}',loc='left',pad=12)
def grid(ax,axis='y'): ax.grid(axis=axis,zorder=0); ax.set_axisbelow(True)
def save(fig,stem):
    fig.savefig(ROOT/(stem+'.png'),dpi=300,metadata={'Software':'MathorCup reproducible plotting bundle',
        'Description':'See 图目与图注.md and data_sources.json for scope, transforms and source data.'})
    fig.savefig(ROOT/(stem+'.svg'))
    plt.close(fig)
    print('SAVED',stem,flush=True)
def heat(ax,a,xlabels=None,ylabels=None,cmap=DIV,vmin=None,vmax=None):
    im=ax.imshow(a,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest')
    if xlabels is not None: ax.set_xticks(range(len(xlabels)),xlabels)
    if ylabels is not None: ax.set_yticks(range(len(ylabels)),ylabels)
    ax.tick_params(length=0); return im
def box(ax,x,y,w,h,label,color=TEAL,small=None):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=.022',
        facecolor=colors.to_rgba(color,.075),edgecolor=color,linewidth=1.4)
    ax.add_patch(p)
    ax.text(x+w/2,y+h*(.60 if small else .5),label,ha='center',va='center',fontsize=13,fontweight='bold')
    if small: ax.text(x+w/2,y+h*.25,small,ha='center',va='center',fontsize=10.8,color=MUTED)
def arrow(ax,a,b,color=MUTED,style='-|>',rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=15,color=color,linewidth=1.5,
        connectionstyle=f'arc3,rad={rad}',shrinkA=3,shrinkB=3))
def diagram_canvas(size=(12,7)):
    fig,ax=plt.subplots(figsize=size); fig.subplots_adjust(left=.025,right=.975,bottom=.025,top=.975)
    ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off'); return fig,ax
def padded_limits(v):
    lo,hi=np.nanmin(v),np.nanmax(v);pad=(hi-lo)*.08 or 1
    return lo-pad,hi+pad
