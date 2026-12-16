"""Интервальная прямая f(x)=a+b*x. Координаты вершин записаны как (a,b)."""
from dataclasses import dataclass
from itertools import combinations, product
from math import atan2, isfinite

EPS = 1e-9


@dataclass(frozen=True)
class Row:
    i: int
    x: float
    lo: float
    hi: float
    h: float = 0.0        # X = [x-h, x+h]

    def __post_init__(self):
        if self.lo > self.hi or self.h < 0 or not all(
                map(isfinite, (self.x, self.lo, self.hi, self.h))):
            raise ValueError("Некорректные границы наблюдения")

    def reserve(self, a, b, mode="TOL"):
        """TOL — включение образа X в Y. UNI — пересечение образа X и Y."""
        if mode not in ("TOL", "UNI"):
            raise ValueError(mode)
        y = a + b*self.x
        return min(y-self.lo, self.hi-y) + (-1 if mode == "TOL" else 1)*abs(b)*self.h


def check(rows):
    # Достаточное условие ограниченности областей и существования максимума.
    if len(rows)<2 or max(r.x-r.h for r in rows) <= min(r.x+r.h for r in rows):
        raise ValueError("Нужны хотя бы два непересекающихся интервала X")


def lines(rows, mode, sign):
    """При фиксированном знаке b ограничение L(b) <= a <= U(b).
    Каждая граница хранится парой (c,d), то есть c + d*b.
    """
    if mode not in ("TOL", "UNI"):
        raise ValueError(mode)
    s = sign if mode == "TOL" else -sign
    lower = [(r.lo,-r.x+s*r.h) for r in rows]
    upper = [(r.hi,-r.x-s*r.h) for r in rows]
    return lower,upper


def cross(u,v):
    return (v[0]-u[0])/(u[1]-v[1])


def optimum(rows, mode="TOL"):
    """Максимум минимального резерва. При b фиксированном оптимум
    по a лежит посередине между верхней и нижней огибающими.
    Разность огибающих кусочно-линейна. Проверяем места смены ветвей.
    """
    check(rows)
    best = None
    for sign in (1,-1):
        low,high = lines(rows,mode,sign)
        slopes = {0.0}
        for family in (low,high):
            for u,v in combinations(family,2):
                if u[1] != v[1]:
                    b = cross(u,v)
                    if sign*b >= 0:
                        slopes.add(b)
        for b in sorted(slopes):
            l = max(c+d*b for c,d in low)
            u = min(c+d*b for c,d in high)
            a = (l+u)/2
            score = (u-l)/2
            if best is None or score > best[2]:
                best = (a,b,score)
    return best


def ordered(points):
    """Удаление повторов и обход выпуклого многоугольника вокруг центра."""
    vertices=[]
    for a,b in points:
        if all(abs(a-c)>EPS or abs(b-d)>EPS for c,d in vertices):
            vertices.append((a,b))
    if len(vertices)<=1:
        return vertices
    ca,cb=(sum(z)/len(vertices) for z in zip(*vertices))
    return sorted(vertices,key=lambda v:atan2(v[1]-cb,v[0]-ca))


def polygons(rows,mode="TOL"):
    """Пересечение полуплоскостей. Ветви по знаку b хранятся раздельно.
    Для точных X достаточно одного выпуклого многоугольника без разбиения.
    Пустое множество, точка и отрезок различаются.
    """
    check(rows)
    split = any(r.h>0 for r in rows)
    result=[]
    for sign in ((1,-1) if split else (1,)):
        low,high = lines(rows,mode,sign)
        edges=low+high
        pts=[(c,0.) for c,d in edges] if split else []
        for u,v in combinations(edges,2):
            if u[1]==v[1]:
                continue
            b=cross(u,v)
            if not split or b*sign>=-EPS:
                pts.append((u[0]+u[1]*b,b))
        part=ordered((a,b) for a,b in pts if all(r.reserve(a,b,mode)>=-EPS for r in rows))
        if part:
            result.append(part)
    return result


def flatten(parts):
    return [v for poly in parts for v in poly]


def area(parts):
    def single(p):
        return .5*abs(sum(a*d-b*c for (a,b),(c,d) in zip(p,p[1:]+p[:1])))
    return sum(single(p) for p in parts)


def bounds(parts,x):
    """Точные границы коридора на заданной вертикали по вершинам частей."""
    vals=[a+b*x for a,b in flatten(parts)]
    return (min(vals),max(vals)) if vals else None


def width(parts,x):
    lo,hi=bounds(parts,x)
    return hi-lo


def mean_width(parts,start,stop):
    """Средняя ширина. На участках между пересечениями прямых трапеция точна."""
    if not parts or start>=stop:
        raise ValueError("Требуется непустое множество и start < stop")
    knots={start,stop}
    for u,v in combinations(flatten(parts),2):
        if u[1]!=v[1]:
            z=cross(u,v)
            if start<z<stop:
                knots.add(z)
    xx=sorted(knots)
    integral=sum((v-u)*(width(parts,u)+width(parts,v))/2 for u,v in zip(xx,xx[1:]))
    return integral/(stop-start)


def analyse(rows, mode="TOL", domain=None):
    a,b,s=optimum(rows,mode)
    parts=polygons(rows,mode)
    if bool(parts)!=(s>=-EPS):
        raise ArithmeticError("Проверка совместности не согласуется с множеством решений")
    vs=flatten(parts)
    if domain is None:
        domain=(min(r.x for r in rows), max(r.x for r in rows))
    return dict(mode=mode, a=a, b=b, score=s, compatible=bool(parts),
                reserves=[r.reserve(a,b,mode) for r in rows],
                polygons=parts, area=area(parts), vertices=len(vs),
                a_range=bounds(parts,0),
                b_range=(min(v[1] for v in vs),max(v[1] for v in vs)) if vs else None,
                mean_width=mean_width(parts,*domain) if vs else None)


def corrections(inn,out):
    """Методы из §6.1. Фиксируем одну и ту же оптимальную прямую INN.
    Сначала проверяем, что эта прямая проходит через все OUT.
    """
    if len(inn)!=len(out) or any((i.x,i.i,i.h)!=(o.x,o.i,o.h) or
            o.lo>i.lo or i.hi>o.hi for i,o in zip(inn,out)):
        raise ValueError("Нарушена вложенность или изменены аргументы")
    a,b,_=optimum(inn)
    if any(o.reserve(a,b)<-EPS for o in out):
        raise ValueError("Прямая INN нарушает OUT. Требуется отдельная коррекция с ограничениями OUT.")
    method1=[i if i.reserve(a,b)>=-EPS else o for i,o in zip(inn,out)]
    # Блоки идут в порядке (6.3). Для каждого x пересекаем оставшиеся строки.
    groups=[("INN",inn),
            ("upper",[Row(i.i,i.x,i.lo,o.hi,i.h) for i,o in zip(inn,out)]),
            ("lower",[Row(i.i,i.x,o.lo,i.hi,i.h) for i,o in zip(inn,out)]),
            ("OUT",out)]
    log=[]
    kept=[[] for _ in inn]
    for name,group in groups:
        for j,r in enumerate(group):
            s=r.reserve(a,b)
            ok=s>=-EPS
            if ok:
                kept[j].append(r)
            log.append(dict(row=len(log)+1,i=r.i,block=name,x=r.x,lo=r.lo,hi=r.hi,
                            reserve=s,keep=int(ok)))
    method2=[Row(rs[0].i,rs[0].x,max(r.lo for r in rs),min(r.hi for r in rs),
                 rs[0].h) for rs in kept]
    return method1,method2,log


def max_coverage(rows):
    """Все самые большие совместные подвыборки при точных X.
    Достаточно рассмотреть вершины пересечений полос с различными наклонами.
    """
    check(rows)
    if any(r.h for r in rows) or len(set(r.x for r in rows))!=len(rows):
        raise ValueError("Требуются точные различные x")
    count=0
    sets={}
    for u,v in combinations(rows,2):
        for y,z in product((u.lo,u.hi),(v.lo,v.hi)):
            b=(z-y)/(v.x-u.x)
            a=y-b*u.x
            ids=tuple(r.i for r in rows if r.reserve(a,b)>=-EPS)
            if len(ids)>count:
                sets={}
                count=len(ids)
            if len(ids)==count:
                sets.setdefault(ids, (a,b))
    return [dict(indices=k, witness=v) for k,v in sorted(sets.items())]
