import unittest
import numpy as np
import pandas as pd
from search import best, latin, feasible
from audit import frontier


class TestBench(unittest.TestCase):
    def test_boundary(self):
        y = np.array([[10,1,.9],[5,1.01,.95],[1,.8,.899]])
        self.assertEqual(best(y,[0,1,2],.9,1),0)
        self.assertIsNone(best(y,[1,2],.9,1))

    def test_tradeoff(self):
        y = np.array([[10,1,.9],[12,2,.9],[11,1,.95]])
        self.assertEqual(list(frontier(y)),[True,False,True])

    def test_budget(self):
        ids = latin(np.random.default_rng(3).random((100,3)),9,64,3)
        self.assertEqual((ids[0],len(set(ids))),(9,64))

    def test_saved_trials(self):
        g = pd.read_csv('grid.csv').values[:,3:]
        t = pd.read_csv('trials.csv')
        self.assertTrue(feasible(g[t.row],g[9,2]-.02,1).all())
        feasible_rows = g[(g[:,2]>=g[9,2]-.02)&(g[:,1]<=1)]
        np.testing.assert_allclose(t.regret_W,g[t.row,0]-feasible_rows[:,0].min(),atol=1e-9)

    def test_splits(self):
        t = pd.read_csv('splits.csv')
        self.assertEqual(len(t),900)
        self.assertTrue((t.pass_both==(t.quality_ok&t.delay_ok)).all())
