import unittest
import pandas as pd
import numpy as np
from generate_data import generate
from train import evaluate

class ProjectTests(unittest.TestCase):
    def test_data(self):
        data = generate(500)
        self.assertEqual(len(data),500)
        self.assertFalse(data.isna().any().any())
        self.assertTrue((data.price_eur>0).all())
        pd.testing.assert_frame_equal(data, generate(500))

    def test_models(self):
        metrics, actual, predictions = evaluate(generate(1000))
        self.assertEqual(len(actual),200)
        self.assertTrue(np.isfinite(metrics[['mae_eur','rmse_eur','r2']]).all().all())
        baseline = metrics.iloc[0].mae_eur
        self.assertTrue((metrics.iloc[1:].mae_eur < baseline).all())
        for pred in predictions.values():
            self.assertEqual(len(pred),len(actual))

if __name__=='__main__':
    unittest.main()
