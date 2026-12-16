"""Совмещение двух прямоугольных интервальных объектов. Python 3.10+."""
import argparse
import csv
import json
from pathlib import Path
from math import degrees, atan2, hypot

from geometry import (Box, angles, cases, intersection, iou, jk, polar_iou,
                      rotated_pair, solve, support, translation)

ROOT=Path(__file__).resolve().parent


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(label, kind, p, q, ax=None, ay=None, t=None):
    jx,jy=[jk(u,v) for u,v in zip(p.axes,q.axes)]
    return dict(case=label,model=kind,ax=ax,ay=ay,t=t,area_X=p.area,
                area_Y=q.area,intersection=intersection(p,q),iou=iou(p,q),
                JK_x=jx,JK_y=jy)


def analyse(label,p,q):
    (a,b),region,J=translation(p,q)
    s,js,candidates_a=solve(p,q,False)
    t,jt,candidates_t=solve(p,q)
    initial=metrics(label,'initial',p,q)
    # Если пересечения нет при любом параметре, не выдаём один из них за единственный.
    # Для диагностики границ оставляем объект без преобразования (a=0 или t=1).
    rows=[initial, metrics(label,'vector',p.shift(a,b),q,a,b),
          metrics(label,'scalar',p.shift(s or 0,s or 0),q,s,s),
          metrics(label,'scale',p.scale(t or 1),q,t=t)]
    ratio=hypot(*q.center)/hypot(*p.center)
    polar=polar_iou(p,q,t or 1)
    details=dict(X=p.flat,Y=q.flat,initial=initial['iou'],a=[a,b],a_region=region,
                 J_vector=J,scalar=s,J_scalar=js,scalar_support=support(p,q,False),
                 t=t,J_scale=jt,scale_support=support(p,q),t_centers=ratio,
                 J_centers=iou(p.scale(ratio),q),
                 angles_X=list(map(degrees,angles(p))),angles_Y=list(map(degrees,angles(q))),
                 J_polar=polar,polar_error=abs(polar-jt))
    candidates=[dict(case=label,model=mode,parameter=x,iou=j)
                for mode,points in [('scalar',candidates_a),('scale',candidates_t)]
                for x,j in points]
    return details,rows,candidates


def angular_scan():
    # Серия на основе B. Ориентация сторон неизменна, центр движется по дуге.
    ref=degrees(atan2(2,1))
    rows=[]
    for angle in sorted([i/10 for i in range(450,801)]+[ref]):
        p,q=rotated_pair(angle)
        t,J,_=solve(p,q)
        rows.append(dict(angle_deg=angle,center_x=q.center[0],center_y=q.center[1],
                         scale=t,J_scale=J,J_vector=translation(p,q)[2]))
    return rows


def j_curves(label,p,q):
    # Сетка только для графика. Значения максимумов вычисляются независимо.
    knots=[v/u for a,b in zip(p.axes,q.axes) for u in a for v in b]
    hi=max(knots)*1.1
    best=solve(p,q)[0]
    grid={hi*i/800 for i in range(1,801)} | set(knots) | {1.}
    if best is not None:
        grid.add(best)
    return [dict(case=label,t=t,iou=iou(p.scale(t),q)) for t in sorted(grid)]


def run(out, custom=None, plots=True):
    out.mkdir(parents=True,exist_ok=True)
    objects=cases()
    if custom:
        pair=json.loads(custom.read_text(encoding='utf-8-sig'))
        objects['D']=Box(*pair['X']),Box(*pair['Y'])
    summary,inputs,rows,candidates,curves={},{},[],[],[]
    for label,(p,q) in objects.items():
        info,values,points=analyse(label,p,q)
        summary[label]=info
        inputs[label]=dict(X=p.flat,Y=q.flat)
        rows.extend(values)
        candidates.extend(points)
        curves.extend(j_curves(label,p,q))
        print(f"{label}: J0={info['initial']:.6f}, J_vector={info['J_vector']:.6f}, "
              f"J_scalar={info['J_scalar']:.6f}, J_scale={info['J_scale']:.6f}, "
              f"t={info['t'] if info['t'] is not None else 'any positive'}")
    for name,obj in [('inputs',inputs),('summary',summary)]:
        (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,
                                          allow_nan=False)+'\n',encoding='utf-8')
    scan=angular_scan()
    save_csv(out/'comparison.csv',rows)
    save_csv(out/'candidates.csv',candidates)
    save_csv(out/'scale_curves.csv',curves)
    save_csv(out/'angle_scan.csv',scan)
    if plots:
        from plots import draw
        draw(out/'figures',objects,summary,scan)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results',help='Каталог результатов')
    parser.add_argument('--custom',type=Path,help='Дополнительная пара D в формате JSON')
    parser.add_argument('--no-plots',action='store_true',help='Только расчёт и таблицы')
    args=parser.parse_args()
    run(args.out,args.custom,not args.no_plots)
