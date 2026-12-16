"""Графики отчёта. Все оси строятся непосредственно по вычисленным величинам."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from methods import METHODS, BAND, autocov, contrast

INK='#183b59'
TEAL='#00796e'
RUST='#bf4c2a'
PURPLE='#7c5497'
GRAY='#7087a0'
COLORS=[INK,TEAL,RUST,PURPLE]
LABELS=['Фурье','АКФ','Переходы через ноль','Хи-квадрат']


def style():
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,
        'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.color':'#dfe6ec',
        'axes.edgecolor':'#8294a4','axes.labelcolor':INK,'text.color':INK,'axes.titlesize':11,
        'axes.titleweight':'bold','xtick.color':INK,'ytick.color':INK,'legend.fontsize':9,
        'lines.linewidth':1.8,'legend.framealpha':.94,'legend.edgecolor':'none'})


def save(fig,path):
    for ax in fig.axes:
        for axis in [ax.xaxis,ax.yaxis]:
            if type(axis.get_major_formatter()).__name__=='ScalarFormatter':
                axis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('.',',')))
    fig.tight_layout(pad=.6)
    fig.savefig(path,dpi=220,facecolor='white')
    plt.close(fig)


def charts(out,t,y,z,k,dt,ref,curves,pv,peak,p1,stats,sim,rows,guide):
    style()
    dest=out/'figures'
    dest.mkdir(exist_ok=True)
    fig,ax=plt.subplots(2,1,figsize=(8.2,4.5))
    ax[0].plot(t,y,color=GRAY,lw=.23)
    ax[0].axvline(t[k],color=RUST,lw=1.5)
    ax[0].set(ylabel='Напряжение, мВ',xlim=(0,t[-1]),title='Исходная запись')
    ax[1].plot(t.reshape(-1,500).mean(1),y.reshape(-1,500).mean(1),color=INK,lw=1.2,label='Средние за 10 мкс')
    ax[1].plot(t,y-z,color=RUST,label='Два уровня')
    ax[1].set(xlabel='Время, мкс',ylabel='Среднее, мВ',xlim=(0,t[-1]),title='Изменение среднего уровня')
    ax[1].legend(loc='upper left')
    save(fig,dest/'01_record.png')

    fig,ax=plt.subplots(1,2,figsize=(8.3,3.25))
    f=np.fft.rfftfreq(len(y),dt)
    for a,zz,title,bounds in zip(ax,[y-y.mean(),z],['Вычтено общее среднее','Вычтены средние участков'],[(0,1.45),(.75,1.55)]):
        a.plot(f,2*abs(np.fft.rfft(zz))/len(y),lw=1,color=INK)
        a.set(xlim=bounds,xlabel='Частота, МГц',title=title)
        a.set_ylim(bottom=0)
        a.axvline(1/ref,ls='--',lw=1.1,color=RUST)
    ax[0].set_ylabel('Амплитуда, мВ')
    ax[0].set_xlim(-.03,1.45)
    ax[1].text(.07,.87,'1,151 МГц',transform=ax[1].transAxes,weight='bold',color=RUST)
    save(fig,dest/'02_spectrum.png')

    fig,ax=plt.subplots(1,2,figsize=(8.3,3.15))
    r=autocov(z)
    ax[0].plot(np.arange(1,176)*dt,r[1:176],color=INK,lw=1.0)
    for j in range(1,5):
        ax[0].axvline(j*ref,ls='--',color=RUST,lw=1)
    ax[0].set(xlabel='Сдвиг, мкс',ylabel='Нормированная АКФ',title='Первые четыре периода')
    f,g=contrast(r,dt,BAND)
    ix=abs(f-1/ref)<.012
    ax[1].plot(f[ix],g[ix],color=TEAL,lw=1.4)
    ax[1].set(xlabel='Частота, МГц',title='Контраст АКФ у максимума')
    ax[1].set_xticks([1.14,1.145,1.15,1.155,1.16])
    save(fig,dest/'03_acf.png')

    fig,a=plt.subplots(figsize=(8.3,3.6))
    wins=[v for v in rows if v['n']==1000 and v['method']=='chi2']
    for j,w in enumerate(wins):
        col=TEAL if abs(w['T']/ref-1)<=.05 else GRAY
        a.plot([j+1,j+1],[w['T_lo'],w['T_hi']],color=col,lw=1.4)
        a.scatter(j+1,w['T'],color=col,s=14,zorder=3)
    a.axhline(ref,ls='--',color=RUST,lw=1.4,label='Период по всей записи')
    a.axvline(k//1000+.5,ls=':',color=INK,label='Граница участков')
    a.set(xlabel='Номер окна из 1000 отсчётов',ylabel='Период, мкс',xlim=(0,len(wins)+1))
    a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.16))
    save(fig,dest/'04_windows.png')

    for mode,num in [('wide','05'),('guided','06')]:
        fig,axes=plt.subplots(1,2,figsize=(8.35,3.4),sharey=True)
        for n,a in zip([100,1000],axes):
            for m,c,label,mk,ls in zip(METHODS,COLORS,LABELS,['o','^','s','x'],['-','-','-.','--']):
                v=[r for r in sim if r['n']==n and r['method']==m and r['mode']==mode]
                a.plot(range(1,11),[r['hit_fraction']*100 for r in v],marker=mk,label=label,
                       color=c,markersize=4,ls=ls,lw=1.55)
            if mode=='guided':
                a.axhline(50,color=GRAY,ls=':',lw=1)
            a.set(xlabel='k   (SNR = 1/k)',xticks=range(1,11),ylim=(-4,104),title=f'N = {n}')
        axes[0].set_ylabel('Попадания в допуск 5 %, %')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
        fig.tight_layout(rect=[0,.105,1,1])
        fig.savefig(dest/f'{num}_{mode}.png',dpi=220)
        plt.close(fig)

    fig,ax=plt.subplots(1,2,figsize=(8.3,3.0))
    for n,col in [(100,INK),(1000,TEAL)]:
        v=[r for r in sim if r['n']==n and r['method']=='chi2' and r['mode']=='wide']
        for a,par in zip(ax,['T','A']):
            a.plot(range(1,11),[100*r['coverage_'+par] for r in v],marker='o',color=col,label=f'N = {n}',ms=4)
            a.set(xlabel='k   (SNR = 1/k)',xticks=range(1,11),title='Период' if par=='T' else 'Амплитуда',ylim=(0,105))
    for a in ax: a.axhline(95,ls='--',color=RUST,lw=1)
    ax[0].set_ylabel('Покрытие, %')
    ax[1].legend(loc='lower left')
    save(fig,dest/'07_coverage.png')

    fig,a=plt.subplots(figsize=(8.3,3.35))
    x=(np.arange(curves.shape[1])+.5)/curves.shape[1]
    for n,c in [(100,GRAY),(1000,TEAL),(len(curves),INK)]:
        a.plot(x,curves[n-1],marker='o',ms=3,lw=1.5,color=c,label=f'n = {n}')
    a.set(xlabel='Фаза в долях периода',ylabel='Отклонение, мВ',xlim=(0,1))
    a.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.17))
    save(fig,dest/'08_profile.png')

    fig,ax=plt.subplots(1,2,figsize=(8.35,3.4),gridspec_kw={'width_ratios':[1.12,1]})
    x=np.arange(1,len(pv)+1)
    for a in ax:
        a.plot(x,pv,color=INK,lw=1.25,label='Peak-Valley')
        a.plot(x,p1,color=RUST,lw=1.25,label='Размах первой гармоники')
        a.set_xlabel('Число периодов n')
    ax[0].set(xscale='log',yscale='log',ylabel='Размах, мВ',title='Все циклы')
    ax[0].set_xticks([1,10,100,1000],['1','10','100','1000'])
    ax[0].set_yticks([5,10,20,50,100],['5','10','20','50','100'])
    ax[1].set(xlim=(500,len(pv)),ylim=(3.8,10),title='После 500 циклов')
    ax[0].legend(fontsize=8)
    save(fig,dest/'09_pv.png')
