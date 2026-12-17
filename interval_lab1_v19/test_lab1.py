"""Проверки алгоритмов и уже сформированных результатов. python -m unittest -v"""
import csv
import json
import unittest
from pathlib import Path
import numpy as np
from methods import (BAND, evaluate, fold, interval_stats, load, model,
                     remove_levels, search_grid, spectra, split_level)
from lab1 import experiment

ROOT = Path(__file__).resolve().parent


class Calculations(unittest.TestCase):
    def test_clean_sine(self):
        t=np.arange(5000)*.02
        f=1.2
        y=4.0+2.4*np.sin(2*np.pi*f*t-.35)
        result=evaluate(t,y,.02)
        for name,row in result.items():
            self.assertAlmostEqual(row['T'],1/f,delta=.005,msg=name)
        for p,v in [('A',2.4),('phi',-.35),('B',4)]:
            self.assertAlmostEqual(result['chi2'][p],v,delta=.001)

    def test_projection(self):
        # Независимая проверка ускоренного профиля прямым решением МНК.
        r=np.random.default_rng(77)
        t=np.arange(100)*.02
        y=r.normal(size=len(t))+np.sin(2*np.pi*1.05*t)
        _,_,f,*_=search_grid(len(t),.02,BAND)
        rss=[]
        for freq in f:
            w=2*np.pi*freq*t
            x=np.column_stack([np.ones(len(y)),np.sin(w),np.cos(w)])
            beta=np.linalg.lstsq(x,y,rcond=None)[0]
            rss.append(np.sum((y-x@beta)**2))
        best=spectra(y,.02,BAND)[1]
        self.assertLessEqual(abs(best-f[np.argmin(rss)]),(f[1]-f[0])*.501)
        direct=model(t,y,best)
        self.assertLessEqual((1-direct['r2'])*np.sum((y-y.mean())**2),min(rss)+1e-5)

    def test_step(self):
        y=np.repeat([-1.,6.],[371,629])
        self.assertEqual(split_level(y),371)
        np.testing.assert_allclose(remove_levels(y,371),0)

    def test_intervals(self):
        a=interval_stats([1,2,5],[3,4,6])
        self.assertIsNone(a['intersection'])
        self.assertEqual(a['modes'],[[2.,3.]])
        self.assertEqual(a['depth'],2)
        self.assertEqual(interval_stats([0,1],[1,2])['intersection'],[1,1])

    def test_folding(self):
        x=3*np.sin(2*np.pi*np.arange(320)/32)
        curves,pv,peak,p1=fold(x,1,32)
        self.assertEqual(curves.shape,(10,32))
        np.testing.assert_allclose(pv,6)
        np.testing.assert_allclose(p1,6)
        np.testing.assert_allclose(peak,3)

    def test_seed(self):
        a=experiment(.87,.02,(1.04,1.26),2,21)[1]
        b=experiment(.87,.02,(1.04,1.26),2,21)[1]
        self.assertEqual(len(a),320)
        np.testing.assert_allclose([x['T'] for x in a],[x['T'] for x in b],equal_nan=True)

    def test_variant(self):
        t,y,d=load(ROOT/'variant_19.csv')
        self.assertEqual(len(y),50000)
        k=split_level(y)
        self.assertEqual(k,19562)
        z=remove_levels(y,k)
        f=spectra(z,d,BAND)[1]
        self.assertAlmostEqual(f,1.15103,delta=5e-5)
        self.assertLess(abs(f-1/evaluate(t,z,d)['acf']['T']),.0003)
        self.assertEqual(len(fold(z,d,1/f)[0]),1151)

    def test_output(self):
        path=ROOT/'results'
        if not (path/'summary.json').exists():
            self.skipTest('Сначала выполните lab1.py')
        s=json.loads((path/'summary.json').read_text())
        def read(name):
            with (path/name).open(encoding='utf-8-sig') as f:
                return list(csv.DictReader(f))
        runs=read('trials.csv')
        self.assertEqual(len(runs),160*s['repeats'])
        self.assertEqual(len(read('long_runs.csv')),8*s['repeats'])
        self.assertEqual(len(read('windows.csv')),4*(499+49))
        self.assertEqual(len(read('peak_valley.csv')),1151)
        for row in read('simulation.csv'):
            sub=[r for r in runs if all(r[v]==row[v] for v in ('n','k','method','mode'))]
            good=sum(bool(r['T']) and abs(float(r['T'])/float(r['true_T'])-1)<=.05 for r in sub)
            self.assertAlmostEqual(good/len(sub),float(row['hit_fraction']))


if __name__=='__main__':
    unittest.main(verbosity=2)
