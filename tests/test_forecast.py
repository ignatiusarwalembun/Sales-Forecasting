"""Synthetic smoke tests. These validate behavior, not real-world accuracy."""
import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.forecast import run, predict_saved, business_metrics
from src.forecast_v1 import prepare

class ForecastTests(unittest.TestCase):
    def test_missing_requires_explicit_permission(self):
        data=pd.DataFrame({'date':['2025-01-01','2025-01-03'],'sales':[4,5]})
        with self.assertRaises(ValueError):
            prepare(data)
        series,missing=prepare(data,True)
        self.assertEqual(missing,1)
        self.assertEqual(series.iloc[1],0)

    def test_zero_actual_percentage_metrics(self):
        score=business_metrics([0,0],[0,1])
        self.assertIsNone(score['wape'])
        self.assertIsNone(score['bias'])

    def test_training_holdout_and_reload(self):
        x=np.arange(240)
        data=pd.DataFrame({'date':pd.date_range('2025-01-01',periods=len(x)).strftime('%Y-%m-%d'),'sales':100+15*np.cos(2*np.pi*x/7)+0.1*x})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pkl'
            result=run(data,7,model_path=path)
            self.assertEqual(result['candidate_count'],19)
            self.assertEqual(len(result['folds']),3)
            self.assertEqual(len(result['validation']),7)
            self.assertEqual(len(result['forecast']),7)
            self.assertLess(result['folds'][-1]['end'],result['validation'][0]['date'])
            self.assertGreater(result['forecast'][0]['date'],result['validation'][-1]['date'])
            self.assertTrue(all(r['sales']>=0 for r in result['forecast']))
            np.testing.assert_allclose(predict_saved(joblib.load(path)),[r['sales'] for r in result['forecast']])

if __name__=='__main__':
    unittest.main()
