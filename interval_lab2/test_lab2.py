"""Проверки аналитических результатов и сравнение с независимыми расчётами."""
import unittest
import csv
from pathlib import Path
from random import Random
from math import isclose, sqrt, atan2, degrees

from geometry import (Box, cases, angles, intersection, iou, jk, polar_iou,
                      ray, rotated_pair, solve, support, translation)
from lab2 import analyse


class Lab2Tests(unittest.TestCase):
    def setUp(self):
        self.data=cases()

    def test_initial(self):
        p,q=self.data['A']
        self.assertEqual(intersection(p,q),2)
        self.assertAlmostEqual(iou(p,q),2/23)
        self.assertAlmostEqual(iou(q,p),2/23)
        self.assertEqual(iou(p,p),1)

    def test_signed_axis(self):
        self.assertAlmostEqual(jk((2,5),(4,8)),1/6)
        self.assertEqual(jk((1,2),(2,4)),0)
        self.assertAlmostEqual(jk((1,2),(3,4)),-1/3)
        self.assertEqual(jk((1,2),(1,2)),1)
        self.assertEqual(iou(Box(1,2,1,2),Box(2,3,1,2)),0)

    def test_transfer_plateau(self):
        p,q=self.data['A']
        (ax,ay),plateau,j=translation(p,q)
        self.assertEqual((ax,ay),(2.5,1.5))
        self.assertEqual(plateau,[(2.,3.),(1.,2.)])
        for a,b in [(2,1),(2,2),(3,2),(3,1),(ax,ay)]:
            self.assertAlmostEqual(iou(p.shift(a,b),q),9/16)
        self.assertLess(iou(p.shift(1.99,1.5),q),j)
        self.assertEqual(solve(p,q,False)[:2],(2.,9/16))

    def test_inside_piece(self):
        p,q=self.data['A']
        t,j,_=solve(p,q)
        self.assertAlmostEqual(t,(184+sqrt(184**2+4*387*688))/(2*387),places=12)
        self.assertGreater(j,iou(p.scale(1.6),q))
        self.assertAlmostEqual(j,0.63764198872186)

    def test_scale_only(self):
        p,q=self.data['B']
        self.assertEqual(solve(p,q)[:2],(5.,1.))
        self.assertEqual(solve(p,q,False)[:2],(None,0.))
        self.assertAlmostEqual(translation(p,q)[2],.04)
        self.assertEqual(angles(p),angles(q))
        self.assertAlmostEqual(support(p,q)[0],45/11)
        self.assertAlmostEqual(support(p,q)[1],55/9)

    def test_disjoint_angles(self):
        p,q=self.data['C']
        self.assertGreater(angles(p)[0],angles(q)[1])
        self.assertEqual(solve(p,q)[:2],(None,0.))
        self.assertEqual(polar_iou(p,q,5.),0.)
        self.assertAlmostEqual(translation(p,q)[2],.04)

    def test_ray(self):
        p,q=self.data['B']
        a=atan2(2,1)
        self.assertAlmostEqual(ray(p,a)[0],.9*sqrt(5))
        self.assertAlmostEqual(ray(q,a)[1],5.5*sqrt(5))
        self.assertAlmostEqual(solve(*rotated_pair(degrees(a)))[1],1.)

    def test_polar_vs_cartesian(self):
        for p,q in self.data.values():
            for t in (1,1.4,1.592086,1.8,4.5,5.,5.6):
                self.assertAlmostEqual(iou(p.scale(t),q),polar_iou(p,q,t),delta=1.e-6)

    def test_reciprocal(self):
        for p,q in self.data.values():
            t,j,_=solve(p,q)
            self.assertAlmostEqual(solve(q,p)[1],j)
            if t:
                self.assertAlmostEqual(iou(q.scale(1/t),p),j)

    def test_random_mesh(self):
        # На каждой паре точный ответ не ниже максимума плотной контрольной сетки.
        rng=Random(1902)
        def random_box():
            x,y,w,h=[rng.uniform(.5,5) for _ in range(4)]
            return Box(x,x+w,y,y+h)
        for _ in range(40):
            p,q=random_box(),random_box()
            for scale in (True,False):
                _,j,_=solve(p,q,scale)
                vals=[(v/u if scale else v-u) for m,n in zip(p.axes,q.axes) for u in m for v in n]
                a,b=min(vals),max(vals)
                f=p.scale if scale else lambda x:p.shift(x,x)
                grid=max(iou(f(a+(b-a)*k/1000),q) for k in range(1001))
                self.assertTrue(grid<=j+1e-10 and j<=1.+1e-10)
            shift=translation(p,q)[2]
            for _ in range(50):
                a,b=rng.uniform(-5,5),rng.uniform(-5,5)
                self.assertLessEqual(iou(p.shift(a,b),q),shift+1e-10)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Box(1,1,1,2)
        with self.assertRaises(ValueError):
            self.data['A'][0].scale(0)
        with self.assertRaises(ValueError):
            solve(Box(-1,1,1,2),self.data['A'][1])

    def test_result_files(self):
        path=Path(__file__).resolve().parent/'results'/'comparison.csv'
        if not path.exists():
            self.skipTest('Сначала запустите lab2.py')
        with path.open(encoding='utf-8-sig') as f:
            data=list(csv.DictReader(f))
        self.assertEqual(len([r for r in data if r['case'] in self.data]),12)
        for name,(p,q) in self.data.items():
            for row in analyse(name,p,q)[1]:
                actual=next(r for r in data if r['case']==name and r['model']==row['model'])
                self.assertTrue(isclose(float(actual['iou']),row['iou'],abs_tol=1e-12))


if __name__=='__main__':
    unittest.main(verbosity=2)
