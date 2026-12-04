
from plot_common import *
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

def draw():
    nodes=read('q2/graph_nodes.csv');edges=read('q2/graph_edges.csv')
    g=nx.Graph();g.add_nodes_from(nodes.feature)
    for row in edges.itertuples():g.add_edge(row.source,row.target,correlation=row.correlation,weight=row.weight)
    modules=nodes.set_index('feature').module.to_dict()
    largest=nodes.groupby('module').size().sort_values(ascending=False).head(5).index.tolist()
    module_colors={m:PALETTE[i] for i,m in enumerate(largest)}
    comps=sorted((sorted(c) for c in nx.connected_components(g) if len(c)>1),key=lambda c:(-len(c),c[0]))
    isolates=sorted(nx.isolates(g));pos={}
    for i,comp in enumerate(comps):
        local=nx.spring_layout(g.subgraph(comp),seed=42,iterations=350,weight='weight')
        xy=np.asarray([local[n] for n in comp]);span=np.ptp(xy,axis=0);span[span==0]=1
        xy=(xy-xy.min(axis=0))/span
        if i==0:xy=xy*np.array([.73,.70])+np.array([.015,.26])
        else:
            k=i-1;col=k%2;row=k//2
            xy=xy*np.array([.079,.068])+np.array([.79+col*.12,.87-row*.115])
        pos.update(dict(zip(comp,xy)))
    ncols=26
    for i,n in enumerate(isolates):pos[n]=np.array([.025+(i%ncols)*.0365,.145-(i//ncols)*.034])
    assert set(pos)==set(g)
    with plt.rc_context({'font.size':10.4,'axes.titlesize':11.7}):
        fig=plt.figure(figsize=(12.8,6.8),layout='constrained')
        gs=fig.add_gridspec(2,2,width_ratios=[1.95,1],height_ratios=[1,1],wspace=.10,hspace=.10)
        a=fig.add_subplot(gs[:,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,1])
        nonisolates=[n for n in g if g.degree(n)>0]
        for positive,col,style in [(True,TEAL,'solid'),(False,CORAL,'dashed')]:
            pairs=[(u,v) for u,v,d in g.edges(data=True) if (d['correlation']>=0)==positive]
            nx.draw_networkx_edges(g,pos,edgelist=pairs,ax=a,edge_color=col,style=style,
                alpha=.42 if positive else .62,width=[.65+1.05*abs(g[u][v]['correlation']) for u,v in pairs])
        nx.draw_networkx_nodes(g,pos,nodelist=nonisolates,ax=a,
            node_color=[module_colors.get(modules[n],'#ADB9C7') for n in nonisolates],
            node_size=[34+14*g.degree(n) for n in nonisolates],edgecolors='white',linewidths=.7)
        nx.draw_networkx_nodes(g,pos,nodelist=isolates,ax=a,node_color='#ADB9C7',node_size=27,node_shape='s',linewidths=0)
        a.text(.79,.988,'其余连通分量',transform=a.transAxes,fontsize=9.3,color=MUTED,va='top')
        a.text(.02,.188,f'全部孤立节点（n={len(isolates)}）',transform=a.transAxes,fontsize=10,color=MUTED)
        a.plot([.02,.98],[.215,.215],c=LIGHT,lw=.9,transform=a.transAxes)
        a.set(xlim=(-.015,1.015),ylim=(-.035,1.045));a.axis('off')
        panel(a,'A',f'官方相关图 · {g.number_of_nodes()}节点 / {g.number_of_edges()}边')
        hs=[Line2D([],[],color=TEAL,lw=1.8,label='正相关'),Line2D([],[],color=CORAL,lw=1.8,ls='--',label='负相关')]
        hs += [Line2D([],[],marker='o',color=module_colors[m],ls='',label=f'大社群{i+1}') for i,m in enumerate(largest)]
        hs += [Line2D([],[],marker='s',color='#ADB9C7',ls='',label='其余节点')]
        a.legend(handles=hs,loc='upper left',bbox_to_anchor=(.0,1.005),ncol=4,fontsize=8.5,
                 columnspacing=.8,handlelength=1.3,handletextpad=.4,labelspacing=.35)
        sizes=nodes.groupby('module').size().value_counts().sort_index();ys=np.arange(len(sizes))
        b.barh(ys,sizes.values,color=PURPLE,height=.64,zorder=3)
        for y,v in zip(ys,sizes.values):b.text(v*1.08,y,str(v),ha='left',va='center',fontsize=9)
        b.set_xscale('log');b.set(xlim=(.8,float(sizes.max())*1.7),yticks=ys,yticklabels=[str(s) for s in sizes.index],
            xlabel='社群数（对数坐标）',ylabel='社群节点数',ylim=(len(sizes)-.4,-.6))
        grid(b,'x');panel(b,'B',f'Louvain社群规模 · {nodes.module.nunique()}个')
        degree=np.array([g.degree(n) for n in g]);xx,counts=np.unique(degree,return_counts=True)
        c.bar(xx,counts,color=TEAL,width=.74,alpha=.88,zorder=3)
        c.set_yscale('log');c.set(xlabel='节点度',ylabel='节点数（对数坐标）',ylim=(.8,max(counts)*1.35),xlim=(-.65,degree.max()+.7))
        c.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7));grid(c,'y');panel(c,'C','全部节点的度分布')
        save(fig,'fig_10_q2_network')

if __name__=='__main__':draw()
