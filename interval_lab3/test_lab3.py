"""Команда для автоматических проверок из каталога проекта: python -m unittest -v."""
import unittest
from itertools import combinations, product
from dataclasses import replace
from random import Random
from tempfile import TemporaryDirectory
from pathlib import Path

from regression import (EPS, Row, analyse, area, bounds, corrections, flatten,
                        max_coverage, mean_width, optimum, polygons, width)
from lab3 import generate, run, third_point, spacing, critical_h


def reference(rows,mode):
    """Независимая проверка по вершинам в трёх координатах (a,b,резерв).
    Каждая грань имеет вид a + x*b + sign*t = c. Для тройки граней
    берём две с одинаковым знаком, определяем b и затем находим t.
    Рассматриваем также сечение b=0.
    """
    scores=[]
    for sign in (1,-1):
        q=sign if mode=='TOL' else -sign
        low=[(r.x-q*r.h,r.lo) for r in rows]
        high=[(r.x+q*r.h,r.hi) for r in rows]
        for L,H in [(low,high),(high,low)]:
            for ((x,y),(u,v)),(z,w) in product(combinations(L,2),H):
                if x==u:
                    continue
                b=(y-v)/(x-u)
                if sign*b < 0:
                    continue
                a=(y+w-(x+z)*b)/2
                t=abs((y-x*b)-(w-z*b))/2
                val=min(r.reserve(a,b,mode) for r in rows)
                if abs(abs(val)-t)<1e-8:
                    scores.append(val)
        scores.append((min(r.hi for r in rows)-max(r.lo for r in rows))/2)
    return max(scores)


class RegressionTests(unittest.TestCase):
    def setUp(self):
        self.y,self.i,self.o=generate(1)
        self.m1,self.m2,self.log=corrections(self.i,self.o)

    def test_generator(self):
        self.assertEqual(self.y,[4.48,5.48,6.11,6.44,7.25,7.86,8.68,9.47,9.45])
        self.assertEqual(self.i[0],Row(1,1,4.3904,4.5696))
        self.assertTrue(all(r.reserve(4,.65)>0 for r in self.o))

    def test_inner_and_outer(self):
        a,b,t=optimum(self.i)
        self.assertAlmostEqual(a,4.0735625)
        self.assertAlmostEqual(b,.633675)
        self.assertAlmostEqual(t,-.1376375)
        self.assertAlmostEqual(optimum(self.o)[2],.3396875)
        self.assertEqual(polygons(self.i),[])
        self.assertTrue(polygons(self.o))
        self.assertEqual([r.i for r in self.i if r.reserve(a,b)<0],[1,2,3,4,8,9])

    def test_expanded_system(self):
        self.assertEqual(len(self.log),36)
        self.assertEqual([d['row'] for d in self.log if not d['keep']],
                         [1,2,3,4,8,9,11,12,17,19,22,27])
        rows=[Row(d['i'],d['x'],d['lo'],d['hi']) for d in self.log]
        self.assertAlmostEqual(optimum(rows)[2],optimum(self.i)[2])
        raw=[r for r,d in zip(rows,self.log) if d['keep']]
        self.assertAlmostEqual(area(polygons(raw)),area(polygons(self.m2)))
        self.assertAlmostEqual(optimum(raw)[2],optimum(self.m2)[2])
        self.assertEqual(self.m2[0],Row(1,1,4.3904,4.928))
        self.assertEqual(self.m2[1],Row(2,2,4.932,5.5896))

    def test_nesting(self):
        for inn,narrow,wide,out in zip(self.i,self.m2,self.m1,self.o):
            self.assertTrue(out.lo<=wide.lo<=narrow.lo<=inn.lo)
            self.assertTrue(out.hi>=wide.hi>=narrow.hi>=inn.hi)
        for l,r in [(self.m2,self.m1),(self.m1,self.o)]:
            p,q=polygons(l),polygons(r)
            self.assertLess(area(p),area(q))
            for a,b in flatten(p):
                self.assertTrue(all(x.reserve(a,b)>=-EPS for x in r))
            for x in range(-2,13):
                self.assertLessEqual(width(p,x),width(q,x)+EPS)

    def test_singleton(self):
        a,b,t=optimum(self.i)
        rows=[replace(r,lo=r.lo+t,hi=r.hi-t) for r in self.i]
        p=polygons(rows)
        self.assertEqual(len(flatten(p)),1)
        self.assertAlmostEqual(bounds(p,5)[0],a+5*b)
        self.assertEqual(area(p),0)
        self.assertAlmostEqual(optimum(rows)[2],0)
        self.assertTrue(all(i.lo>=o.lo and i.hi<=o.hi for i,o in zip(rows,self.o)))

    def test_segment(self):
        p=polygons([Row(1,0,0,0),Row(2,1,1,2)])
        self.assertEqual(len(flatten(p)),2)
        self.assertEqual(area(p),0)
        self.assertEqual(bounds(p,2),(2,4))

    def test_control(self):
        _,i,o=generate(1,.01)
        m1,m2,_=corrections(i,o)
        self.assertEqual(m1,i)
        self.assertEqual(m2,i)
        self.assertGreater(optimum(i)[2],0)
        self.assertAlmostEqual(mean_width(polygons(i),1,9),.19318928571428584)

    def test_twin_manual_example_18(self):
        # Вторичная проверка на примере 18 из §6.1 пособия А. Н. Баженова и Т. О. Яворук.
        centers=[5.5,5.5,6,7,8,8,8.5,9,9.5]
        i,o=[[Row(x,x,v*(1-r),v*(1+r)) for x,v in enumerate(centers,1)] for r in (.02,.10)]
        u,v,_=corrections(i,o)
        self.assertEqual([x.i for x,y in zip(i,u) if x==y],[4])
        self.assertLess(area(polygons(v)),area(polygons(u)))
        self.assertLess(area(polygons(u)),area(polygons(o)))

    def test_max_coverage_exhaustive(self):
        allsets=set()
        for n in range(9,1,-1):
            for subset in combinations(self.i,n):
                if polygons(subset):
                    allsets.add(tuple(r.i for r in subset))
            if allsets:
                break
        self.assertEqual(n,6)
        self.assertEqual(allsets,{d['indices'] for d in max_coverage(self.i)})

    def test_add_third(self):
        s=third_point()
        self.assertEqual(s['base']['forecast_6'],(7.,9.))
        self.assertEqual(s['wide']['polygons'],s['base']['polygons'])
        self.assertAlmostEqual(s['narrow']['area'],.04)
        self.assertAlmostEqual(s['conflict']['score'],-.15)
        self.assertIsNone(s['conflict']['forecast_2'])

    def test_spacing(self):
        for r in spacing():
            self.assertAlmostEqual(r['slope_hi']-r['slope_lo'],2/r['distance'])
            self.assertAlmostEqual(r['future_width'],1+4/r['distance'])

    def test_point_vs_interval_x(self):
        for data in (self.i,self.o):
            self.assertEqual(polygons(data,'UNI'),polygons(data,'TOL'))
            self.assertAlmostEqual(optimum(data,'UNI')[2],optimum(data,'TOL')[2])
        rows=[replace(r,h=.3) for r in self.i]
        self.assertFalse(polygons(rows,'TOL'))
        self.assertTrue(polygons(rows,'UNI'))
        self.assertAlmostEqual(critical_h(self.i,'UNI'),.1376375/.633675)
        self.assertAlmostEqual(critical_h(self.o,'TOL'),.3396875/.683375)

    def test_descending_and_both_signs(self):
        decreasing=[Row(1,1,4,6,.1),Row(2,3,1,2,.1)]
        flat=[Row(1,1,2,4,.1),Row(2,3,2,4,.1)]
        for mode in ['UNI','TOL']:
            self.assertTrue(all(b<0 for a,b in flatten(polygons(decreasing,mode))))
            self.assertEqual(len(polygons(flat,mode)),2)
            self.assertAlmostEqual(optimum(flat,mode)[2],1)
        self.assertLess(area(polygons(flat,'TOL')),area(polygons(flat,'UNI')))

    def test_random_comparison(self):
        rng=Random(314)
        for _ in range(30):
            rows=[Row(k,k,rng.uniform(-5,2),rng.uniform(2,5),rng.uniform(0,.3)) for k in range(6)]
            for mode in ('TOL','UNI'):
                self.assertAlmostEqual(optimum(rows,mode)[2],reference(rows,mode),places=8)
                for a,b in flatten(polygons(rows,mode)):
                    for r in rows:
                        low,high=sorted((a+b*(r.x-r.h),a+b*(r.x+r.h)))
                        if mode=='TOL':
                            self.assertTrue(low>=r.lo-EPS and high<=r.hi+EPS)
                        else:
                            self.assertTrue(high>=r.lo-EPS and low<=r.hi+EPS)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Row(1,0,5,4)
        with self.assertRaises(ValueError):
            optimum([Row(1,1,2,3),Row(2,1,2,4)])
        with self.assertRaises(ValueError):
            corrections(self.o,self.i)

    def test_repeated_experiment(self):
        with TemporaryDirectory() as d:
            s=run(d,plots=False)
            self.assertEqual(s['series']['inner_incompatible'],98)
            self.assertEqual(s['series']['strictly_smaller'],39)
            self.assertEqual(s['series']['M2_truth'],40)
            self.assertTrue((Path(d)/'summary.json').is_file())


if __name__=='__main__':
    unittest.main(verbosity=2)
