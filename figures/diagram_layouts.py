"""Distinct diagram layouts with a shared scientific color palette.

Method text follows the final implementation, not the older reference image.
All coordinates are axes fractions; no data/model transformations occur here.
"""
from plot_common import *
from matplotlib.patches import Rectangle


def frame(ax,x,y,w,h,color=TEAL,fill=False,lw=1.6,dashed=False):
    # Keep the diagram white and use the palette only for borders; this matches
    # the clean reference diagrams and leaves the statistical figures to carry
    # the filled-color encoding.
    ax.add_patch(Rectangle((x,y),w,h,facecolor='white',
                           edgecolor=color,linewidth=lw,linestyle='--' if dashed else '-'))


def text(ax,x,y,s,size=15,bold=False,color=INK):
    ax.text(x,y,s,ha='center',va='center',fontsize=size,fontweight='bold' if bold else 'normal',
            color=color,linespacing=1.55)


def heading(ax,x,s,color):
    text(ax,x,.956,s,19,True)
    ax.plot([x-.065,x+.065],[.922,.922],color=color,lw=2)


def canvas(core='求解内核',color=TEAL):
    fig,ax=diagram_canvas((12,8.8))
    heading(ax,.125,'输入数据',TEAL);heading(ax,.515,core,color);heading(ax,.875,'输出成果',color)
    frame(ax,.02,.245,.21,.65,TEAL)
    frame(ax,.27,.245,.49,.65,color,lw=2.5)
    frame(ax,.80,.245,.18,.65,color)
    return fig,ax


def step(ax,y,title,body,color=TEAL,h=.19):
    frame(ax,.29,y,.45,h,color,True)
    text(ax,.515,y+h*.76,title,16,True)
    text(ax,.515,y+h*.36,body,14.5)


def connectors(ax,y=.57,color=TEAL):
    arrow(ax,(.23,y),(.27,y),TEAL)
    arrow(ax,(.76,y),(.80,y),color)


def footer(ax,title,items,color=TEAL):
    frame(ax,.02,.025,.96,.17,color,dashed=True)
    text(ax,.50,.164,title,15,True)
    ax.plot([.035,.965],[.139,.139],color=color,lw=1)
    w=.96/len(items)
    for i,s in enumerate(items):
        if i:ax.plot([.02+i*w]*2,[.043,.123],color=LIGHT,lw=1.3)
        text(ax,.02+(i+.5)*w,.083,s,13)


def card(ax,x,y,w,h,title,body,color=TEAL,size=14):
    frame(ax,x,y,w,h,color,True)
    text(ax,x+w/2,y+h*.73,title,size+1,True)
    text(ax,x+w/2,y+h*.31,body,size)


def stage(ax,y,label,color=TEAL):
    text(ax,.5,y,label,17,True)
    ax.plot([.025,.31],[y,y],color=color,lw=1.3)
    ax.plot([.69,.975],[y,y],color=color,lw=1.3)


def roadmap():
    # Vertical stages and parallel branches, following the supplied roadmap HTML.
    fig,ax=diagram_canvas((12,10.5))
    stage(ax,.965,'Ⅰ  数据准备',TEAL)
    card(ax,.025,.835,.46,.095,'样本对齐与特征口径','250 款酒样 · 231 项特征 · 50 维感官',TEAL,14)
    card(ax,.515,.835,.46,.095,'数据语义与测量坐标','保留负值 / 缺失 · 风格标签 · 相关矩阵',TEAL,14)
    arrow(ax,(.5,.835),(.5,.79),TEAL)
    stage(ax,.765,'Ⅱ  三问并行求解')
    xs=[.025,.35,.675]; w=.30
    rows=[
        ('问题一 · 感官评分',TEAL,[('连续感官回归','中位数填补 + ExtraTrees'),('训练内分级校准','内层 OOF → 6 个有序切点'),('相对等级输出','外层 OOF / 新样本接口')]),
        ('问题二 · 关联溯源',PURPLE,[('逐维关键因素','|Pearson r| Top-3 + 方向'),('共表达图解释','官方相关矩阵 → Louvain'),('正式方法重采样','500 次完整 Bootstrap')]),
        ('问题三 · 生成迁移',CORAL,[('风格条件生成','逐风格收缩高斯 + 校准'),('多起点约束搜索','候选终点 × 21 插值步长'),('迁移与感官画像','严格守卫 + 固定问题一模型')])]
    for x,(title,c,items) in zip(xs,rows):
        text(ax,x+w/2,.718,title,16,True,c)
        for y,(t,b) in zip([.59,.455,.32],items):
            card(ax,x,y,w,.105,t,b,c,13.3)
        for y in [.59,.455]:arrow(ax,(x+w/2,y),(x+w/2,y-.03),c)
        arrow(ax,(x+w/2,.32),(x+w/2,.285),c)
    stage(ax,.265,'Ⅲ  结果核验',CORAL)
    for x,c,t,b in zip(xs,[TEAL,PURPLE,CORAL],['预测有效性','关联可靠性','生成与迁移质量'],
                       ['QWK / 秩相关 / 缺失压力','因素稳定性 / 社群覆盖','分布保真 / 支持域 / 缺陷守卫']):
        card(ax,x,.14,w,.09,t,b,c,12.6)
    stage(ax,.105,'Ⅳ  综合交付',TEAL)
    frame(ax,.025,.018,.95,.056,TEAL,True)
    text(ax,.5,.046,'相对评分表   ·   Top-3 证据表   ·   生成谱与迁移谱   ·   可复现代码',15,True)
    save(fig,'fig_01_roadmap')



def q1():
    fig,ax=canvas('预测内核')
    text(ax,.125,.71,'化合物 / 理化谱\n250 × 231\n保留负值与真实缺失',15)
    text(ax,.125,.405,'连续感官值\n250 × 50',15)
    step(ax,.69,'① 训练侧预处理与参考等级','中位数填补 · 保留全部样本\n真实标签分位边界定义参考等级')
    step(ax,.475,'② 多输出 ExtraTrees 回归','400 棵树 → 50 维连续预测\n训练集内 2 折 OOF 供校准',TEAL)
    step(ax,.26,'③ 分布匹配分级','内层预测按参考累计比例校准\n6 个单调切点 → 0–6 相对等级',PURPLE)
    for y in [.69,.475]:arrow(ax,(.515,y),(.515,y-.025),TEAL)
    connectors(ax)
    text(ax,.89,.73,'0–6 相对等级表',15,True)
    text(ax,.89,.57,'250 款 × 50 维\n折外预测汇总',15)
    text(ax,.89,.365,'另训全量模型\n供新样本与画像使用',13.5)
    footer(ax,'验证方案与防泄漏',['样本级外层 5 折\n风格尽量平衡','主评价 30 维 A/F\nQWK · Spearman','缺失压力检验\n10% / 20% / 30%','填补、切点、模型\n均在训练侧拟合'])
    save(fig,'fig_05_q1_mechanism')


def q2():
    # Two evidence tracks converge; bootstrap feeds the exact published ranking.
    fig,ax=diagram_canvas((12,9.1))
    card(ax,.025,.855,.56,.12,'样本级观测','231 项化学 / 理化特征 + 50 维连续感官值',TEAL,14.5)
    card(ax,.64,.855,.335,.12,'官方化合物相关矩阵','附件 2',PURPLE,14.5)
    arrow(ax,(.305,.855),(.305,.80),TEAL)
    arrow(ax,(.8075,.855),(.8075,.80),PURPLE)
    text(ax,.305,.782,'因素排序主线',16,True,TEAL)
    text(ax,.8075,.782,'社群解释支线',16,True,PURPLE)
    card(ax,.025,.615,.56,.135,'逐维绝对 Pearson 排序','按 |r| 选择 Top-3，保留正负方向',TEAL,15)
    card(ax,.64,.615,.335,.135,'相关图 → Louvain','|r| ≥ 0.6 建边 · 社群划分',PURPLE,14)
    arrow(ax,(.305,.615),(.305,.555),TEAL)
    arrow(ax,(.8075,.615),(.8075,.555),PURPLE)
    card(ax,.025,.38,.56,.175,'完整 Bootstrap × 500','按酒款有放回抽样\n每次重新计算正式 Pearson Top-3',CORAL,15)
    card(ax,.64,.38,.335,.175,'模块与替代因素','映射 Top-3 所属社群\n统计社群覆盖与替代因素',PURPLE,14)
    arrow(ax,(.585,.47),(.64,.47),PURPLE)
    # A compact curved return arrow marks the 500 resamples without crossing
    # the box or the horizontal evidence link.
    ax.add_patch(FancyArrowPatch((.075,.395),(.075,.545),arrowstyle='-|>',
        mutation_scale=14,color=CORAL,linewidth=1.5,
        connectionstyle='arc3,rad=1.15',shrinkA=3,shrinkB=3))
    text(ax,.105,.47,'重复\n500 次',11.5,True,CORAL)
    for x,c in [(.305,CORAL),(.8075,PURPLE)]:arrow(ax,(x,.38),(x,.315),c)
    card(ax,.025,.145,.95,.17,'汇聚为逐维 Top-3 证据表','因素与方向   ·   入选频率   ·   Jaccard   ·   社群覆盖\n附件 6 同源旁证 + 化学名称与类别核对',TEAL,15)
    text(ax,.5,.072,'网络用于解释，不改写排序；因素与社群分母分别定义；关联不代表因果。',13.5,color=MUTED)
    save(fig,'fig_14_q2_mechanism')



def q3():
    # Top inputs / two independent branches / joint delivery, as in the PDF.
    fig,ax=diagram_canvas((12,10.6))
    card(ax,.025,.875,.30,.105,'真实谱与风格标签','22 种风格 · 小样本长尾',TEAL,14)
    card(ax,.35,.875,.30,.105,'源酒与目标风格','Pils/Lager → Tripel',PURPLE,14)
    card(ax,.675,.875,.30,.105,'固定问题一预测器','画像与预测等级守卫',TEAL,14)
    for x,c in [(.175,TEAL),(.5,PURPLE),(.825,TEAL)]:arrow(ax,(x,.875),(x,.835),c)
    card(ax,.10,.73,.80,.105,'测量坐标与接口准备','训练侧标准化   ·   保护量及尺度核对   ·   固定感官预测接口',TEAL,15)
    # Branching line is a workflow split, not a claim that generated data train transfer.
    ax.plot([.26,.26,.74,.74],[.675,.705,.705,.675],color=MUTED,lw=1.4)
    ax.plot([.5,.5],[.73,.705],color=MUTED,lw=1.4)
    text(ax,.26,.652,'风格条件生成',17,True,TEAL)
    text(ax,.74,.652,'跨风格约束迁移',17,True,CORAL)
    ax.plot([.025,.495],[.63,.63],color=TEAL,lw=1.6)
    ax.plot([.525,.975],[.63,.63],color=CORAL,lw=1.6)
    card(ax,.025,.485,.47,.125,'逐风格收缩高斯','n < 10：对角协方差\n采样 → 中心 / 总方差校准 → 截断',TEAL,14)
    card(ax,.525,.485,.45,.125,'多起点 × 21 插值步长','均值差 / 目标均值 / 真实目标酒\n48 个共享高斯候选终点',PURPLE,14)
    for x,c in [(.26,TEAL),(.75,PURPLE)]:arrow(ax,(x,.485),(x,.455),c)
    card(ax,.025,.33,.47,.125,'分布保真与近邻诊断','边际 / 联合结构 · DCR / 覆盖\n分类判回仅作样本内一致性',TEAL,14)
    card(ax,.525,.33,.45,.125,'严格守卫与支持域','5 项化学不升 + 6 项预测等级不升\n满足目标近邻支持后比较综合目标',CORAL,14)
    for x,c in [(.26,TEAL),(.75,CORAL)]:arrow(ax,(x,.33),(x,.30),c)
    card(ax,.025,.185,.47,.115,'生成谱与感官画像','每风格 100 条化合物谱\n固定预测器 → 0–6 相对等级',TEAL,14)
    card(ax,.525,.185,.45,.115,'最优可行迁移 / 原样保留','无可行改进则回退源酒\n双乙酰缺失的 2 款保留、未核验',CORAL,14)
    # Orthogonal merge into final deliverable.
    for x,c in [(.26,TEAL),(.75,CORAL)]:
        ax.plot([x,x,.5],[.185,.15,.15],color=c,lw=1.4)
    arrow(ax,(.5,.15),(.5,.112),TEAL)
    frame(ax,.10,.028,.80,.084,TEAL,True)
    text(ax,.5,.07,'生成化合物谱 + 感官画像 + 迁移前后缺陷对比',16,True)
    save(fig,'fig_15_q3_mechanism')


