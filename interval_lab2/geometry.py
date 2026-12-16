"""Геометрия ЛР2. Координаты прямоугольника заданы в порядке x0, x1, y0, y1."""
from dataclasses import dataclass
from math import atan2, cos, sin, sqrt, pi, hypot, isfinite, isclose
from itertools import product


@dataclass(frozen=True)
class Box:
    x0: float
    x1: float
    y0: float
    y1: float

    def __post_init__(self):
        if not (self.x0 < self.x1 and self.y0 < self.y1 and
                all(map(isfinite, self.flat))):
            raise ValueError('Требуются конечные границы и положительные длины.')

    @property
    def flat(self):
        return (self.x0, self.x1, self.y0, self.y1)

    @property
    def axes(self):
        return ((self.x0, self.x1), (self.y0, self.y1))

    @property
    def area(self):
        return (self.x1 - self.x0) * (self.y1 - self.y0)

    @property
    def center(self):
        return ((self.x0+self.x1)/2, (self.y0+self.y1)/2)

    def shift(self, a, b):
        return Box(self.x0+a, self.x1+a, self.y0+b, self.y1+b)

    def scale(self, t):
        if t <= 0:
            raise ValueError('Масштаб должен быть положительным.')
        return Box(*(v*t for v in self.flat))


def from_center(x, y, rx, ry):
    return Box(x-rx, x+rx, y-ry, y+ry)


def cases():
    # A — частичное пересечение. B, C — неопределённость ±10 % по обеим осям.
    def relative(x, y):
        return from_center(x, y, x/10, y/10)
    return {'A': (from_center(3.5,3.5,1.5,1.5), from_center(6,5,2,2)),
            'B': (relative(1,2), relative(5,10)),
            'C': (relative(1,2), relative(10,5))}


def jk(u, v):
    """Знаковая интервальная мера Жаккара по одной координате."""
    return (min(u[1],v[1])-max(u[0],v[0]))/(max(u[1],v[1])-min(u[0],v[0]))


def intersection(p, q):
    lengths = [max(0.,min(a[1],b[1])-max(a[0],b[0])) for a,b in zip(p.axes,q.axes)]
    return lengths[0]*lengths[1]


def iou(p, q):
    common = intersection(p,q)
    return common/(p.area+q.area-common)


def translation(p, q):
    """Середина множества оптимальных сдвигов, весь прямоугольник оптимумов и J."""
    regions = [tuple(sorted((v[0]-u[0],v[1]-u[1]))) for u,v in zip(p.axes,q.axes)]
    a,b = [sum(z)/2 for z in regions]
    return (a,b),regions,iou(p.shift(a,b),q)


def _width(p,q,z,scale):
    # На участке без смены границ длина пересечения на оси равна m*z+b.
    moving = [(v,0.) if scale else (1.,v) for v in p]
    value = lambda pair: pair[0]*z + pair[1]
    right = min([moving[1], (0.,q[1])], key=value)
    left = max([moving[0], (0.,q[0])], key=value)
    if value(right) <= value(left):
        return (0.,0.)
    return (right[0]-left[0], right[1]-left[1])


def _roots(a,b,c):
    eps = 1e-13*max(abs(a),abs(b),abs(c),1e-100)
    if abs(a) < eps:
        return [] if abs(b) < eps else [-c/b]
    disc = b*b-4*a*c
    if disc < 0:
        return []
    return [(-b+sqrt(disc))/(2*a), (-b-sqrt(disc))/(2*a)]


def support(p,q,scale=True):
    """Открытый диапазон J>0. Для масштаба предполагается первый квадрант."""
    if scale and min(*p.flat,*q.flat)<=0:
        raise ValueError('Для радиальной задачи нужны строго положительные координаты.')
    intervals = [(v[0]/u[1],v[1]/u[0]) if scale else (v[0]-u[1],v[1]-u[0])
                 for u,v in zip(p.axes,q.axes)]
    lo,hi = max(z[0] for z in intervals),min(z[1] for z in intervals)
    return (lo,hi) if lo<hi else None


def solve(p,q,scale=True):
    """Глобальный максимум IoU для tX либо X+(a,a).
    Возвращает представитель решения, максимум и список проверенных кандидатов.
    Если совместить объекты невозможно, любой допустимый параметр оптимален.
    """
    bounds = support(p,q,scale)
    if bounds is None:
        return None,0.,[]
    knots=sorted({(y/x if scale else y-x)
                  for u,v in zip(p.axes,q.axes) for x,y in product(u,v)})
    points=set(knots)
    for lo,hi in zip(knots,knots[1:]):
        mid=(lo+hi)/2
        (m,b),(n,d)=[_width(u,v,mid,scale) for u,v in zip(p.axes,q.axes)]
        # I=Az²+Bz+C. D=Uz²+V — сумма площадей. J=I/(D-I).
        # Знак производной задаёт I'D-ID' = -BUz²+2(AV-CU)z+BV.
        A,B,C=m*n,m*d+n*b,b*d
        U,V=(p.area,q.area) if scale else (0.,p.area+q.area)
        points.update(z for z in _roots(-B*U,2*(A*V-C*U),B*V) if lo<z<hi)
    funcs = p.scale if scale else lambda z:p.shift(z,z)
    scores=[(z,iou(funcs(z),q)) for z in sorted(points)]
    best=max(j for z,j in scores)
    arg=min(z for z,j in scores if isclose(j,best,abs_tol=1e-12,rel_tol=1e-12))
    return arg,best,scores


def angles(p):
    if min(p.flat)<=0:
        raise ValueError('Для полярной записи нужен первый квадрант.')
    return atan2(p.y0,p.x1), atan2(p.y1,p.x0)


def ray(p,theta):
    """Радиальный отрезок на луче theta. При пустом сечении верхняя граница меньше нижней."""
    co,si=cos(theta),sin(theta)
    return max(p.x0/co,p.y0/si),min(p.x1/co,p.y1/si)


def polar_iou(p,q,t=1.,steps=1024):
    """Проверка через независимое интегрирование по углу с весом r.
    Делим сектор в углах всех вершин, включая пересечения рёбер двух фигур.
    На каждом участке используем составную формулу средних прямоугольников.
    """
    if t<=0 or steps<1:
        raise ValueError('Требуются положительный масштаб и число шагов.')
    u,v=angles(p),angles(q)
    lo,hi=max(u[0],v[0]),min(u[1],v[1])
    if lo>=hi:
        return 0.
    cuts={lo,hi}
    for x in (t*p.x0,t*p.x1,q.x0,q.x1):
        for y in (t*p.y0,t*p.y1,q.y0,q.y1):
            a=atan2(y,x)
            if lo<a<hi:
                cuts.add(a)
    cuts=sorted(cuts)
    area=0.
    for a,b in zip(cuts,cuts[1:]):
        h=(b-a)/steps
        for i in range(steps):
            theta=a+(i+.5)*h
            r,s=ray(p,theta)
            w,z=ray(q,theta)
            area+=.5*h*max(0.,min(t*s,z)**2-max(t*r,w)**2)
    return area/(t*t*p.area+q.area-area)


def rotated_pair(degrees):
    """Малый объект B и большой прямоугольник с фиксированными сторонами 1 и 2."""
    p,q=cases()['B']
    R=hypot(*q.center)
    u=degrees*pi/180
    return p,from_center(R*cos(u),R*sin(u),.5,1.)
