"""Рисунки отчёта. Расчёт границ по вершинам выполняет regression.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import numpy as np
from regression import bounds, width, EPS

INK="#173956"
TEAL="#00796e"
RUST="#b54324"
BLUE="#2a63a0"
SLATE="#587794"
GREEN="#d4f1e8"
COLORS={"INN":TEAL,"M1":RUST,"M2":TEAL,"OUT":SLATE}
FILL={"OUT":"#dce8f2","M1":"#fac5a7","M2":"#8bd4c1","INN":"#8bd4c1"}


def fmt(v,pos=None):
    return f"{v:g}".replace(".",",").replace("-","−")


def save(fig,dest,name):
    for a in fig.axes:
        for axis in [a.xaxis,a.yaxis]:
            if type(axis.get_major_formatter()).__name__=="ScalarFormatter":
                axis.set_major_formatter(FuncFormatter(fmt))
    fig.tight_layout(pad=.65,w_pad=1.1)
    fig.savefig(dest/name,dpi=235,facecolor="white")
    plt.close(fig)


def bars(ax,rows,color,label=None,w=2,caps=5,dx=0,offset=lambda r:0):
    for j,r in enumerate(rows):
        l,u=r.lo-offset(r),r.hi-offset(r)
        ax.errorbar(r.x+dx,(u+l)/2,yerr=(u-l)/2,ecolor=color,elinewidth=w,
                    color=color,capsize=caps,capthick=min(w,2),fmt="none",
                    label=label if j==0 else None)


def inputs(dest,g,s):
    fig,a=plt.subplots(figsize=(8.5,3.25))
    x=np.linspace(.5,9.5,128)
    a.plot(x,s['truth'][0]+s['truth'][1]*x,ls='--',c=INK,lw=1.5,label='Исходная прямая')
    bars(a,g['OUT'],SLATE,'OUT, ±10 %',1.5,6)
    bars(a,g['INN'],TEAL,'INN, ±2 %',3.6,4)
    a.scatter(range(1,10),[(r.lo+r.hi)/2 for r in g['INN']],s=14,c=INK,zorder=5)
    a.set(xlabel='Аргумент x',ylabel='Значение y',xticks=range(1,10),xlim=(.5,9.5))
    a.legend(loc='upper left')
    save(fig,dest,'01_twins.png')


def diagnostics(dest,g,s):
    fig,(a,c)=plt.subplots(1,2,figsize=(8.8,3.45))
    inner=s['models']['INN']
    grid=np.sort(np.r_[np.linspace(.48,.86,360),[v['b'] for v in s['models'].values()]])
    a.axhline(0,color=INK,lw=1)
    for key in ['OUT','INN']:
        scores=[(min(r.hi-r.x*b for r in g[key])-max(r.lo-r.x*b for r in g[key]))/2
                for b in grid]
        color=COLORS[key]
        a.plot(grid,scores,c=color,label=key)
        v=s['models'][key]
        a.scatter(v['b'],v['score'],s=33,c=color,zorder=5)
    a.set(xlabel='Наклон b',ylabel='Максимум Tol по a',title='Проверка совместности')
    a.legend(loc='lower center',ncol=2)
    vals=inner['reserves']
    c.bar(range(1,10),vals,color=[RUST if y<-EPS else TEAL for y in vals],width=.68)
    c.axhline(0,c=INK,lw=1)
    c.set(xlabel='Номер наблюдения',xticks=range(1,10),title='Резервы для INN',ylabel='Резерв',ylim=(-.18,.18))
    save(fig,dest,'02_reserves.png')


def changed(dest,g,s):
    fig,axes=plt.subplots(1,2,figsize=(8.7,3.45),sharey=True)
    a,b=s['models']['INN']['a'],s['models']['INN']['b']
    def shift(r):
        return a+b*r.x
    for ax,key,name in zip(axes,['M1','M2'],['М1. Полная замена','М2. Одна граница']):
        ax.axhline(0,color=INK,lw=1.2,ls='--')
        bars(ax,g[key],COLORS[key],w=2.2,offset=shift)
        bars(ax,g['INN'],INK,w=3.3,caps=2.5,offset=shift)
        ax.set(xlabel='Номер наблюдения',xticks=range(1,10),title=name)
    axes[0].set_ylabel('Отклонение от прямой INN')
    save(fig,dest,'03_correction.png')


def params(dest,g,s):
    fig,(a,c)=plt.subplots(1,2,figsize=(8.75,3.85))
    for ax,keys,title in [(a,['OUT','M1','M2'],'Все решения'),(c,['M1','M2'],'После коррекции')]:
        for k in keys:
            for poly in s['models'][k]['polygons']:
                xx,yy=zip(*poly)
                ax.fill(xx,yy,fc=FILL[k],ec=COLORS[k],lw=1.6,label=k)
                ax.scatter(xx,yy,c=COLORS[k],s=12)
        ax.scatter(*s['truth'],marker='*',s=120,zorder=8,c=INK,label='Заданные a, b')
        ax.set(xlabel='Свободный член a',ylabel='Наклон b',title=title)
        ax.legend(loc='upper right',fontsize=8.5)
        ax.margins(x=.08,y=.1)
    save(fig,dest,'04_parameters.png')


def band(ax,parts,xx,k,offset=lambda x:0):
    if not parts:
        return
    lo,hi=np.array([bounds(parts,x) for x in xx]).T-offset(xx)
    ax.fill_between(xx,lo,hi,color=FILL[k],edgecolor=COLORS[k],linewidth=1.3,label=k)


def corridors(dest,g,s):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.9,3.7),gridspec_kw={'width_ratios':[1.16,1]})
    xx=np.linspace(0,11,551)
    def true(x):
        return s['truth'][0]+x*s['truth'][1]
    for k in ['OUT','M1','M2']:
        parts=s['models'][k]['polygons']
        band(a,parts,xx,k)
        b.plot(xx,[width(parts,x) for x in xx],color=COLORS[k],label=k)
    a.plot(xx,true(xx),c=INK,ls="--",lw=1.15)
    bars(a,g['INN'],INK,w=1.1,caps=2)
    a.set(title='Коридоры прямых',ylabel='Значение y')
    b.set(title='Ширина сечения',ylabel='Ширина')
    for ax in [a,b]:
        ax.axvline(1,c=SLATE,ls=':',lw=1.25)
        ax.axvline(9,c=SLATE,ls=':',lw=1.25)
        ax.set(xlabel='Аргумент x',xlim=(0,11),xticks=[0,1,3,5,7,9,11])
    a.legend(loc='upper left',fontsize=8.6)
    save(fig,dest,'05_corridors.png')


def tol_uni(dest,g,s,scan):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.8,3.6))
    for ax,key in [(a,'INN'),(b,'OUT')]:
        xs=[r['h'] for r in scan]
        ax.axhline(0,c=INK,lw=1.0)
        for mode,color in [('TOL',RUST),('UNI',TEAL)]:
            ys=[r[key+'_'+mode+'_score'] for r in scan]
            ax.plot(xs,ys,color=color,label=mode)
            ax.scatter(.3,ys[30],color=color,s=28,zorder=4)
        h=s['thresholds'][key+('_UNI' if key=='INN' else '_TOL')]
        if h is not None:
            ax.axvline(h,c=SLATE,lw=1.3,ls='--')
            ax.annotate(fmt(round(h,3)),(h,0),xytext=(-6,9 if key=='INN' else -16),textcoords='offset points',
                        ha="right",color=INK)
        ax.set(xlabel='Полуширина h интервала X',title=key,xlim=(0,.60))
        ax.legend(loc='upper left',fontsize=8.7,ncol=2)
    a.set_ylabel('Наибольший резерв')
    save(fig,dest,'06_tol_uni.png')


def additional(dest,s):
    fig,axs=plt.subplots(1,3,figsize=(8.8,3.4),sharey=True)
    xx=np.linspace(-.15,6,300)
    for ax,key,name in zip(axs,['wide','narrow','conflict'],['Избыточный','Уточняющий','Несовместный']):
        step=s['third_point'][key]
        band(ax,s['third_point']['base']['polygons'],xx,'OUT')
        band(ax,step['polygons'],xx,'M2')
        for x,y,h in [(0,2,.5),(4,6,.5),(2,sum(step['third'])/2,(step['third'][1]-step['third'][0])/2)]:
            ax.errorbar(x,y,yerr=h,c=RUST if x==2 else INK,capsize=5,fmt="none",capthick=2,elinewidth=3)
        ax.set(xlabel='Аргумент x',xticks=[0,2,4,6],title=name,xlim=(-.5,6.25),ylim=(1,9.3))
    axs[0].set_ylabel('Значение y')
    save(fig,dest,'07_third.png')


def repeat(dest,s,reps):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.65,3.38),gridspec_kw={'width_ratios':[1.24,1]})
    rows=sorted(reps,key=lambda r:r['M1_width'])
    for k in ['OUT','M1','M2']:
        a.plot(range(1,len(rows)+1),[r[k+'_width'] for r in rows],c=COLORS[k],lw=1.45,label=k)
    a.set(xlabel='Номер после сортировки по М1',ylabel='Средняя ширина',title='Коридоры на [1; 9]',xlim=(1,100))
    a.legend(loc='upper left',ncol=3,fontsize=8.6,handlelength=1.25,columnspacing=.8)
    a.set_ylim(0,1.22*a.get_ylim()[1])
    keys=['OUT','M1','M2']
    vals=[s['series'][k+'_truth'] for k in keys]
    b.barh([2,1,0],vals,height=.56,color=[COLORS[k] for k in keys])
    b.set(yticks=[2,1,0],yticklabels=keys,title='Исходная прямая допустима',
          xlabel='Число выборок из 100',xlim=(0,110),xticks=[0,25,50,75,100])
    for v,y in zip(vals,[2,1,0]):
        b.text(v-3,y,str(v),ha='right',va='center',color='white',weight='bold')
    save(fig,dest,'08_series.png')


def draw(dest,groups,summary,scan,reps):
    dest.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.7,'axes.spines.top':False,
        'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#dde6eb',
        'axes.edgecolor':'#93a4b2','axes.labelcolor':INK,'text.color':INK,'axes.titlesize':11.7,
        'axes.titleweight':'bold','xtick.color':INK,'ytick.color':INK,'legend.fontsize':9.4,
        'lines.linewidth':2,'legend.framealpha':.94,'legend.edgecolor':'none'})
    for fn in (inputs,diagnostics,changed,params,corridors):
        fn(dest,groups,summary)
    tol_uni(dest,groups,summary,scan)
    additional(dest,summary)
    repeat(dest,summary,reps)
