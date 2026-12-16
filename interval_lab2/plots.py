"""Научные иллюстрации к ЛР2. Создаются без графического интерфейса."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from math import degrees, atan2, radians
from geometry import angles, ray, iou, jk, solve

NAVY='#173956'
BLUE='#24609a'
TEAL='#01786c'
ORANGE='#bb492b'
GRAY='#758a9c'
TURQ='#9cdbcb'
SAND='#f8b79a'


def setup():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.2,'axes.spines.top':False,
        'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#dce4ea',
        'axes.edgecolor':'#8ca1b0','axes.labelcolor':NAVY,'text.color':NAVY,'axes.titlesize':11,
        'axes.titleweight':'bold','xtick.color':NAVY,'ytick.color':NAVY,'legend.fontsize':9.3,
        'lines.linewidth':2,'legend.framealpha':.95,'legend.edgecolor':'none'})


def fmt(v,pos=None):
    return f'{v:g}'.replace('.',',').replace('-','−')


def save(fig,out,name,rect=(0,0,1,1)):
    for a in fig.axes:
        for axis in [a.xaxis,a.yaxis]:
            if type(axis.get_major_formatter()).__name__=='ScalarFormatter':
                axis.set_major_formatter(FuncFormatter(fmt))
    fig.tight_layout(pad=.65,rect=rect)
    fig.savefig(out/name,dpi=230,facecolor='white')
    plt.close(fig)


def box(a,p,src):
    c=TEAL if src else ORANGE
    fc=TURQ if src else SAND
    a.add_patch(Rectangle((p.x0,p.y0),p.x1-p.x0,p.y1-p.y0,
                          facecolor=fc,alpha=.45,edgecolor='none'))
    a.add_patch(Rectangle((p.x0,p.y0),p.x1-p.x0,p.y1-p.y0,facecolor='none',
                          edgecolor=c,lw=1.9 if src else 2.4,ls='--' if src else '-'))


def pair(a,p,q):
    box(a,q,False)
    box(a,p,True)
    a.set_aspect('equal',adjustable='box')


def boxes(out,objects):
    fig,axes=plt.subplots(1,3,figsize=(8.55,3.55))
    for ax,(label,(p,q)),title in zip(axes,objects.items(),
                    ['A. Пересечение','B. Один луч','C. Разные лучи']):
        pair(ax,p,q)
        if label!='A':
            for u,color in zip([p,q],[TEAL,ORANGE]):
                xx,yy=u.center
                ax.plot([0,1.14*xx],[0,1.14*yy],c=color,ls=':',lw=1.25,zorder=0)
        top=9 if label=='A' else 12
        ax.set(xlim=(0,top),ylim=(0,top),xticks=range(0,top+1,3),yticks=range(0,top+1,3),
               title=title,xlabel='x',ylabel='y')
    handles=[Patch(facecolor=TURQ,edgecolor=TEAL,ls='--',label='X — преобразуемый объект'),
             Patch(facecolor=SAND,edgecolor=ORANGE,label='Y — неподвижный объект')]
    fig.legend(handles=handles,loc='lower center',ncol=2)
    save(fig,out,'01_pairs.png',(0,.09,1,1))


def measures(out,p,q):
    x=np.linspace(-5,10,601)
    u,v=p.axes[0],q.axes[0]
    s=np.array([jk((u[0]+d,u[1]+d),v) for d in x])
    fig,a=plt.subplots(figsize=(8.1,2.98))
    a.axhline(0,lw=.9,c=GRAY)
    a.plot(x,s,color=ORANGE,label='Знаковая мера JK')
    a.plot(x,np.maximum(s,0),ls='--',c=NAVY,label='Обычный индекс для проекций')
    a.scatter([-1,6],[0,0],zorder=5,c=TEAL,s=32)
    a.axvspan(2,3,color=TURQ,alpha=.38)
    a.set(xlim=(-5,10),ylim=(-.46,.88),xticks=range(-5,11),xlabel='Сдвиг по горизонтали',ylabel='Мера совместности')
    a.legend(loc='upper right')
    save(fig,out,'02_measures.png')


def shifts(out,p,q):
    fig,(ax,profile)=plt.subplots(1,2,figsize=(8.4,3.6),gridspec_kw={'width_ratios':[1.,1.08]})
    x=np.linspace(-1,6,211)
    y=np.linspace(-2,5,211)
    def length(delta,i):
        u,v=p.axes[i],q.axes[i]
        return np.maximum(0,np.minimum(u[1]+delta,v[1])-np.maximum(u[0]+delta,v[0]))
    common=length(y,1)[:,None]*length(x,0)
    z=common/(p.area+q.area-common)
    cmap=LinearSegmentedColormap.from_list('iou',['#eef4f8','#a5ded2','#378c92','#143b5b'])
    ax.grid(False)
    im=ax.imshow(z,extent=(-1,6,-2,5),origin='lower',cmap=cmap,interpolation='bilinear')
    fig.colorbar(im,ax=ax,shrink=.86,pad=.04,ticks=[0,.15,.3,.45,.56])
    ax.add_patch(Rectangle((2,1),1,1,ec='#ffd171',fc='none',lw=2))
    ax.plot([-1,5],[-1,5],ls='--',c=ORANGE,lw=1.4)
    ax.plot(2.5,1.5,'o',c='white',ms=4)
    ax.set(xlabel='Сдвиг по x',ylabel='Сдвиг по y',title='Векторный перенос')
    xx=np.linspace(-2,6,401)
    profile.plot(xx,[iou(p.shift(v,v),q) for v in xx],color=TEAL)
    profile.scatter([2],[.5625],color=ORANGE,zorder=4)
    profile.annotate('J = 0,5625',(2,.5625),xytext=(9,-4),textcoords='offset points')
    profile.set(xlim=(-2,6),ylim=(-.02,.63),title='Равные компоненты',xlabel='Общий сдвиг a',ylabel='J')
    save(fig,out,'03_shift.png')


def scales(out,objects):
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.32))
    for ax,k,lo,hi in zip(axes,['A','B'],[.4,3.7],[3.8,6.5]):
        p,q=objects[k]
        t,j,_=solve(p,q)
        vals=np.sort(np.r_[np.linspace(lo,hi,900),t])
        ax.plot(vals,[iou(p.scale(x),q) for x in vals],color=NAVY)
        ax.scatter([t],[j],s=34,color=ORANGE,zorder=5)
        ax.axvline(t,ls=':',lw=1.2,color=ORANGE)
        ax.set(xlim=(lo,hi),ylim=(-.03,j*1.15),xlabel='Масштаб t',ylabel='J',title='Случай '+k)
        ax.annotate('t = '+fmt(round(t,4)),(t,j),xytext=(10,-3),textcoords='offset points',color=ORANGE)
    save(fig,out,'04_scale.png')


def polar(out,objects):
    fig,axes=plt.subplots(1,2,figsize=(8.45,3.6))
    for a,k,bounds in zip(axes,['B','C'],[(57,69),(18,72)]):
        p,q=objects[k]
        for b,c,fill in [(q,ORANGE,SAND),(p,TEAL,TURQ)]:
            xs=np.linspace(*angles(b),501)
            radii=np.array([ray(b,x) for x in xs])
            a.fill_between(np.degrees(xs),radii[:,0],radii[:,1],color=fill,alpha=.65)
            a.plot(np.degrees(xs),radii,c=c,lw=1.6)
        a.set(xlim=bounds,ylim=(0,13.3),xlabel='Угол, градусы',ylabel='Радиус r',title='Случай '+k)
        a.text(degrees(sum(angles(q))/2),8.7,'Y',ha='center',color=ORANGE,weight='bold')
        a.text(degrees(sum(angles(p))/2),3.65,'X',ha='center',color=TEAL,weight='bold')
    save(fig,out,'05_polar.png')


def results(out,objects,summary):
    fig,axes=plt.subplots(2,3,figsize=(8.55,5.65))
    for col,k in enumerate(['A','B','C']):
        p,q=objects[k]
        s=summary[k]
        for row,u in enumerate([p.shift(*s['a']),p.scale(s['t'] or 1)]):
            a=axes[row,col]
            pair(a,u,q)
            if k=='C' and row==1:
                a.set(xlim=(0,12),ylim=(0,12),xticks=[0,4,8,12],yticks=[0,4,8,12])
            else:
                boxsize=max(q.x1-q.x0,q.y1-q.y0,u.x1-u.x0,u.y1-u.y0)
                x,y=q.center
                w=.81*boxsize
                a.set(xlim=(x-w,x+w),ylim=(y-w,y+w))
            a.set_title(k+'     J = '+fmt(round(iou(u,q),4)))
            if col==0:
                a.set_ylabel('Перенос' if row==0 else 'Масштабирование',weight='bold')
    save(fig,out,'06_alignment.png')


def sensitivity(out,scan):
    fig,a=plt.subplots(figsize=(8.3,3.26))
    x=[r['angle_deg'] for r in scan]
    a.plot(x,[r['J_scale'] for r in scan],color=TEAL,label='Масштабирование')
    a.plot(x,[r['J_vector'] for r in scan],color=ORANGE,ls='--',label='Векторный перенос')
    center=degrees(atan2(2,1))
    a.scatter([center],[1],s=28,c=NAVY,zorder=6)
    a.annotate('63,435°',(center,1),xytext=(9,-3),textcoords='offset points',weight='bold')
    a.set(xlabel='Угол направления на центр Y, градусы',ylabel='Максимум J',
          xlim=(45,80),ylim=(-.025,1.08),xticks=range(45,81,5))
    a.legend(loc='upper left')
    save(fig,out,'07_sensitivity.png')


def draw(out,objects,summary,scan):
    setup()
    out.mkdir(parents=True,exist_ok=True)
    boxes(out,objects)
    measures(out,*objects['A'])
    shifts(out,*objects['A'])
    scales(out,objects)
    polar(out,objects)
    results(out,objects,summary)
    sensitivity(out,scan)
    if 'D' in objects:
        p,q=objects['D']
        d=summary['D']
        fig,axes=plt.subplots(1,3,figsize=(8.6,3.2))
        for a,u,title in zip(axes,[p,p.shift(*d['a']),p.scale(d['t'] or 1)],
                             ['Исходные','Перенос','Масштаб']):
            pair(a,u,q)
            a.autoscale_view()
            a.set_title(title+'   J = '+fmt(round(iou(u,q),3)))
        save(fig,out,'08_custom.png')
