"""ЛР 3. Запуск: python lab3.py. Для расчётов без графиков достаточно Python 3.10+."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from random import Random

from regression import (EPS, Row, analyse, area, bounds, corrections, flatten,
                        max_coverage, mean_width, optimum, polygons, width)

ROOT = Path(__file__).resolve().parent
TRUTH = (4.0, .65)
NAMES = ("INN", "OUT", "M1", "M2")


def generate(seed,noise=.05):
    rng=Random(seed)
    xs=range(1,10)
    y=[round((TRUTH[0]+TRUTH[1]*x)*(1+rng.uniform(-noise,noise)),2) for x in xs]
    def make(q):
        return [Row(x,x,round((1-q)*m,4),round((1+q)*m,4)) for x,m in zip(xs,y)]
    return y,make(.02),make(.10)


def save_csv(out,name,rows):
    records=list(rows)
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def forecast(fits):
    for k in range(221):
        x=k/20
        row=dict(x=x,truth=TRUTH[0]+x*TRUTH[1])
        for key,fit in fits.items():
            v=bounds(fit['polygons'],x)
            row[key+'_lo'],row[key+'_hi']=v or (None,None)
        yield row


def sweep(inn,out):
    for k in range(61):
        h=k/100
        row={'h':h}
        for key,sample in [('INN',inn),('OUT',out)]:
            rows=[replace(r,h=h) for r in sample]
            for mode in ('TOL','UNI'):
                fit=analyse(rows,mode)
                for m in ('score','area','compatible'):
                    row[key+'_'+mode+'_'+m]=fit[m]
        yield row


def critical_h(rows,mode):
    """Бисекция по полуширине X. Поиск перехода на [0, 0.6]."""
    def score(h):
        return optimum([replace(r,h=h) for r in rows],mode)[2]
    a,b=0.,.6
    if abs(score(a))<1e-13:
        return 0.
    if score(a)*score(b)>0:
        return None
    for _ in range(48):
        m=(a+b)/2
        if (score(m)>=0)==(score(a)>=0):
            a=m
        else:
            b=m
    return (a+b)/2


def third_point():
    base=[Row(1,0,1.5,2.5),Row(2,4,5.5,6.5)]
    options={'base':None,'wide':(3.25,4.75),'narrow':(4.2,4.4),'conflict':(4.8,5.2)}
    results={}
    for name,extra in options.items():
        rows=base+[Row(3,2,*extra)] if extra else base
        fit=analyse(rows)
        fit.update(third=extra, forecast_2=bounds(fit['polygons'],2),
                   forecast_6=bounds(fit['polygons'],6))
        results[name]=fit
    return results


def spacing():
    for d in (2,4,8,16):
        rows=[Row(1,0,1.5,2.5),Row(2,d,d+1.5,d+2.5)]
        p=polygons(rows)
        yield dict(distance=d,slope_lo=min(b for a,b in flatten(p)),
                   slope_hi=max(b for a,b in flatten(p)),
                   midpoint_width=width(p,d/2),future_width=width(p,d+2))


def series(n=100):
    for seed in range(1,n+1):
        y,inn,out=generate(seed)
        m1,m2,log=corrections(inn,out)
        row=dict(seed=seed,Tol_INN=optimum(inn)[2],
                 changed=sum(r!=s for r,s in zip(inn,m1)))
        for key,group in [('OUT',out),('M1',m1),('M2',m2)]:
            p=polygons(group)
            row[key+'_area']=area(p)
            row[key+'_width']=mean_width(p,1,9)
            row[key+'_truth']=int(all(r.reserve(*TRUTH)>=-EPS for r in group))
        yield row


def run(out,seed=1,plots=True):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    y,inn,outer=generate(seed)
    m1,m2,log=corrections(inn,outer)
    groups=dict(zip(NAMES,[inn,outer,m1,m2]))
    fits={k:analyse(rows) for k,rows in groups.items()}
    for k,rows in groups.items():
        fits[k]['truth_inside']=all(r.reserve(*TRUTH)>=-EPS for r in rows)
    a,b,s=optimum(inn)
    delta=max(0.,-s)
    expanded=[replace(r,lo=r.lo-delta,hi=r.hi+delta) for r in inn]
    uniform=analyse(expanded)
    uniform.update(delta=delta,inside_outer=all(u.lo>=o.lo-EPS and u.hi<=o.hi+EPS
                                              for u,o in zip(expanded,outer)))
    inputs=[]
    for x,(v,i,o,u,w) in enumerate(zip(y,inn,outer,m1,m2),1):
        pred=a+b*x
        action='lower' if pred<i.lo-EPS else 'upper' if pred>i.hi+EPS else 'keep'
        inputs.append(dict(i=x,x=x,truth=TRUTH[0]+TRUTH[1]*x,y=v,
                     inn_lo=i.lo,inn_hi=i.hi,out_lo=o.lo,out_hi=o.hi,
                     fitted=pred,reserve=i.reserve(a,b),action=action,
                     m1_lo=u.lo,m1_hi=u.hi,m2_lo=w.lo,m2_hi=w.hi))
    scan=list(sweep(inn,outer))
    critical=dict(INN_UNI=critical_h(inn,"UNI"),OUT_TOL=critical_h(outer,"TOL"))
    uncertain={k+'_'+m:analyse([replace(r,h=.30) for r in group],m)
               for k,group in [('INN',inn),('OUT',outer)] for m in ('TOL','UNI')}
    seq=third_point()
    check=max_coverage(inn)
    reps=list(series())
    counts=dict(experiments=len(reps),inner_incompatible=sum(
        r['Tol_INN']<-EPS for r in reps),strictly_smaller=sum(
        r['M2_area']<r['M1_area']-EPS for r in reps))
    for key in ['OUT','M1','M2']:
        counts[key+'_truth']=sum(r[key+'_truth'] for r in reps)
        counts[key+'_avg']=sum(r[key+'_width'] for r in reps)/len(reps)
    # Контроль с прежними случайными числами и меньшим отклонением.
    y0,i0,o0=generate(seed,.01)
    control=dict(INN=analyse(i0),OUT=analyse(o0))
    save_csv(out,'control_data',(dict(x=i.x,y=m,inn_lo=i.lo,inn_hi=i.hi,
        out_lo=o.lo,out_hi=o.hi) for i,o,m in zip(i0,o0,y0)))
    save_csv(out,'control_corridors',forecast(control))
    summary=dict(seed=seed,truth=TRUTH,models=fits,uniform=uniform,control=control,
        negative_indices=[r['i'] for r in inputs if r['reserve']<-EPS],
        excluded_rows=[r['row'] for r in log if not r['keep']],
        coverage=check,third_point=seq,h_030=uncertain,
        thresholds=critical,series=counts)
    save_csv(out,'data',inputs)
    save_csv(out,'extended',log)
    save_csv(out,'corridors',forecast(fits))
    save_csv(out,'vertices',(dict(model=key,component=j,vertex=i,a=a0,b=b0)
             for key,res in {**fits,**uncertain}.items()
             for j,p in enumerate(res['polygons'],1) for i,(a0,b0) in enumerate(p,1)))
    save_csv(out,'uncertainty',scan)
    save_csv(out,'spacing',spacing())
    save_csv(out,'series',reps)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,
                                                allow_nan=False)+'\n',encoding='utf-8')
    if plots:
        from plots import draw
        draw(out/'figures',groups,summary,scan,reps)
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'results',help='Каталог результатов')
    ap.add_argument('--seed',type=int,default=1,help='Начальное состояние для основной выборки')
    ap.add_argument('--no-plots',action='store_true',help='Расчёты без рисунков')
    args=ap.parse_args()
    result=run(args.out,args.seed,not args.no_plots)
    for name,r in result['models'].items():
        print(f"{name:4} max Tol={r['score']:+.7f}  a={r['a']:.7f}  b={r['b']:.7f}  "
              f"vertices={r['vertices']}  area={r['area']:.8f}")
    print('INN violations:',result['negative_indices'])
    print('Excluded rows:',result['excluded_rows'])
    print('Results:',args.out)
