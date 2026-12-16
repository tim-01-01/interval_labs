"""Лабораторная работа № 1, вариант 19. Запуск: python lab1.py"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from methods import (BAND, METHODS, evaluate, fold, interval_stats, load,
                     remove_levels, spectra, split_level)

ROOT = Path(__file__).resolve().parent
SEED = 190026
PARAMS = ('T','A','phi','B')


def save_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k:('' if isinstance(v,float) and not np.isfinite(v) else v)
                        for k,v in r.items()})


def observations(t,y,k,dt,ref):
    rows, stats, groups = [], [], {}
    for n in (100,1000):
        for part,(a,b) in enumerate(((0,k),(k,len(y))),1):
            for i in range(a,b-n+1,n):
                # Сохраняем глобальное начало отсчёта фазы.
                for m,r in evaluate(t[i:i+n],y[i:i+n],dt,details=True).items():
                    rows.append(dict(n=n,part=part,start=i,method=m,**r))
        for m in METHODS:
            block = [r for r in rows if r['n']==n and r['method']==m]
            ts = np.array([r['T'] for r in block])
            acc = np.abs(ts/ref-1)<=0.05
            q = np.nanpercentile(ts,[2.5,50,97.5])
            stats.append(dict(n=n,method=m,total=len(block),valid=int(np.isfinite(ts).sum()),
                              hits=int(acc.sum()),hit_fraction=acc.mean(),p025=q[0],
                              median=q[1],p975=q[2]))
            if m=='chi2':
                groups[str(n)] = interval_stats([r['T_lo'] for r in block],
                                                [r['T_hi'] for r in block])
    return rows, stats, groups


def experiment(ref,dt,guide,repeats,seed):
    """Новые шум и фаза в каждом опыте. Пара методов получает один и тот же ряд."""
    rng=np.random.default_rng(seed)
    output, trials = [], []
    for n in (100,1000):
        t=np.arange(n)*dt
        for divisor in range(1,11):
            for j in range(repeats):
                # Опорный период записи задаёт масштаб. Точный период опыта меняется.
                T = ref / rng.uniform(.90,1.10)
                phi = rng.uniform(-np.pi,np.pi)
                A,B = 2.4, 3.0
                y=B+A*np.sin(2*np.pi*t/T+phi)+rng.normal(0,A*divisor,n)
                for mode,band in [('wide',BAND),('guided',guide)]:
                    for m,r in evaluate(t,y,dt,band,details=True).items():
                        row=dict(n=n,k=divisor,run=j,mode=mode,method=m,true_T=T,
                                 true_phi=phi,T=r['T'],A=r['A'],phi=r['phi'],B=r['B'],
                                 T_error=abs(r['T']/T-1),A_error=abs(r['A']-A),
                                 B_error=abs(r['B']-B),
                                 phi_error=abs(np.angle(np.exp(1j*(r['phi']-phi)))))
                        if m=='chi2':
                            row.update(T_lo=r['T_lo'],T_hi=r['T_hi'],A_lo=r['A_lo'],A_hi=r['A_hi'],
                                       cover_T=int(r['T_lo']<=T<=r['T_hi']),
                                       cover_A=int(r['A_lo']<=A<=r['A_hi']))
                        trials.append(row)
            for mode in ('wide','guided'):
                for m in METHODS:
                    rows=[r for r in trials[-8*repeats:] if r['method']==m and r['mode']==mode]
                    te=np.array([r['T_error'] for r in rows])
                    info=dict(n=n,k=divisor,snr=1/divisor,mode=mode,method=m,
                              runs=len(rows),valid=int(np.isfinite(te).sum()),
                              hit_fraction=(te<=.05).mean(),hit_2pct=(te<=.02).mean(),
                              pilot_hits=np.mean([abs(2/sum(guide)/r['true_T']-1)<=.05 for r in rows]))
                    for param in PARAMS:
                        err=[r[param+'_error'] for r in rows]
                        info['median_abs_'+param+'_error']=np.nanmedian(err) if np.isfinite(te).any() else np.nan
                    if m=='chi2':
                        for param in ('T','A'):
                            info['coverage_'+param]=np.mean([r['cover_'+param] for r in rows])
                            info['mean_width_'+param]=np.mean([r[param+'_hi']-r[param+'_lo'] for r in rows])
                    output.append(info)
        print(f'N={n}: {10*repeats} сигналов',flush=True)
    return output,trials


def long_samples(t,k,dt,segments,repeats,seed):
    """Разброс оценок при повторном наблюдении подогнанной модели каждого участка."""
    rng=np.random.default_rng(seed+1)
    runs, bands=[], []
    for (a,b),fit in zip([(0,k),(k,len(t))],segments):
        x=t[a:b]
        clean=fit['B']+fit['A']*np.sin(2*np.pi*x/fit['T']+fit['phi'])
        start=len(runs)
        for j in range(repeats):
            y=clean+rng.normal(0,fit['sigma'],len(x))
            for m,r in evaluate(x,y,dt).items():
                # Выбираем ветвь фазы, ближайшую к фазе задающей модели.
                r['phi']=fit['phi']+np.angle(np.exp(1j*(r['phi']-fit['phi'])))
                runs.append(dict(part=fit['part'],run=j,method=m,**r))
        for m in METHODS:
            sample=[r for r in runs[start:] if r['method']==m]
            q=dict(part=fit['part'],method=m,runs=len(sample))
            for key in PARAMS:
                q[key+'_p025'],q[key+'_median'],q[key+'_p975']=np.nanpercentile(
                    [r[key] for r in sample],[2.5,50,97.5])
            bands.append(q)
        print('Повторные наблюдения:',fit['part'],flush=True)
    return runs,bands


def run(path, out, repeats=200, seed=SEED, plots=True):
    out.mkdir(exist_ok=True,parents=True)
    t,y,dt=load(path)
    k=split_level(y)
    z=remove_levels(y,k)
    # Независимая от синтетических опытов подсказка по первым 200 мкс исходной записи.
    pilot=spectra(y[:10000],dt,BAND)[0]
    guide=(float(.90*pilot),float(1.10*pilot))
    fits=[]
    for part,tt,yy in [('full',t,z),('first',t[:k],y[:k]),('second',t[k:],y[k:])]:
        for mode,band in [('wide',BAND),('guided',guide)]:
            for m,r in evaluate(tt,yy,dt,band,True).items():
                fits.append(dict(part=part,mode=mode,method=m,**r))
    save_csv(out/'fits.csv',fits)
    main=next(r for r in fits if r['part']=='full' and r['method']=='chi2' and r['mode']=='wide')
    ref=main['T']
    segments=[r for r in fits if r['part']!='full' and r['method']=='chi2' and r['mode']=='wide']
    seg_stats={par:interval_stats([s[par+'_lo'] for s in segments],
                                  [s[par+'_hi'] for s in segments]) for par in PARAMS}
    print(f'Граница {k}, t={t[k]:.2f} мкс. T={ref:.8f} мкс. f={1/ref:.7f} МГц.')
    curves,pv,peak,p1=fold(z,dt,ref)
    levels=[1,5,10,25,50,100,200,500,1000,len(pv)]
    save_csv(out/'peak_valley.csv',[dict(cycles=i+1,pv=pv[i],peak_abs=peak[i],pv_first_harmonic=p1[i])
                                   for i in range(len(pv))])
    save_csv(out/'profiles.csv',[dict(phase=(j+.5)/curves.shape[1],
                              **{f'n_{n}':curves[n-1,j] for n in levels if n<=len(pv)})
                              for j in range(curves.shape[1])])
    rows,stats,groups=observations(t,y,k,dt,ref)
    save_csv(out/'windows.csv',rows)
    save_csv(out/'window_stats.csv',stats)
    sim,trials=experiment(ref,dt,guide,repeats,seed)
    save_csv(out/'simulation.csv',sim)
    save_csv(out/'trials.csv',trials)
    long_runs,bands=long_samples(t,k,dt,segments,repeats,seed)
    save_csv(out/'long_runs.csv',long_runs)
    save_csv(out/'long_ranges.csv',bands)
    info=dict(N=len(y),dt=dt,split=k,split_us=t[k],means=[y[:k].mean(),y[k:].mean()],
              T=ref,f=1/ref,period_samples=ref/dt,cycles=len(pv),intervals=seg_stats,
              window_intervals=groups,seed=seed,repeats=repeats,band=BAND,guide=guide,pilot=pilot,
              amplitude_snr=main['A']/main['sigma'],pv_full=pv[-1],
              last200=[pv[-200:].min(),pv[-200:].max()])
    (out/'summary.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False),
                                    encoding='utf-8')
    if plots:
        from plots import charts
        charts(out,t,y,z,k,dt,ref,curves,pv,peak,p1,stats,sim,rows,guide)
    print('Результаты:',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'variant_19.csv')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--repeats',type=int,default=200)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--no-plots',action='store_true')
    args=p.parse_args()
    if args.repeats<1:
        p.error('repeats должен быть положительным')
    run(args.data,args.out,args.repeats,args.seed,not args.no_plots)
