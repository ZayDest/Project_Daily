import unittest
import numpy as np
from benchmark import phase_states, FidelityKernel, make_dataset, evaluate, model_specs

class KernelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 0.], [0.4, -0.2], [-0.3, 1.1], [1., 0.8]])

    def test_states_are_normalized(self):
        for entangle in (False, True):
            states = phase_states(self.x, scale=1.0, entangle=entangle)
            self.assertEqual(states.shape, (4, 4))
            np.testing.assert_allclose(np.sum(np.abs(states)**2, axis=1), 1.)

    def test_fidelity_is_unit_diagonal_symmetric_psd(self):
        K = FidelityKernel(scale=1.0, entangle=True)(self.x, self.x)
        np.testing.assert_allclose(K, K.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(K), 1.)
        self.assertGreaterEqual(np.linalg.eigvalsh(K).min(), -1e-10)
        self.assertTrue(np.all((K >= 0) & (K <= 1+1e-12)))

    def test_product_map_matches_analytic_overlap(self):
        K = FidelityKernel(scale=0.5, entangle=False)(self.x, self.x)
        expected = np.prod(np.cos(0.5 * (self.x[:, None, :]-self.x[None, :, :]))**2, axis=2)
        np.testing.assert_allclose(K, expected, atol=1e-12)

    def test_repeated_rows_overlap_one(self):
        K=FidelityKernel()(self.x[:1], self.x[[0,1]])
        self.assertEqual(K.shape,(1,2))
        self.assertAlmostEqual(K[0,0],1.)

    def test_entanglement_changes_kernel(self):
        a=FidelityKernel(entangle=False)(self.x,self.x)
        b=FidelityKernel(entangle=True)(self.x,self.x)
        self.assertFalse(np.allclose(a,b))

    def test_invalid_input_rejected(self):
        for x in (np.array([[np.nan, 0.]]),np.empty((2,0)),np.zeros((2,11))):
            with self.assertRaises(ValueError): phase_states(x)

class BenchmarkTests(unittest.TestCase):
    def test_deterministic_synthetic_data(self):
        a,b = make_dataset('xor', 80, 11)
        c,d = make_dataset('xor', 80, 11)
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)
        self.assertEqual(set(b), {0,1})

    def test_shuffled_labels_preserve_features_and_counts(self):
        x,y=make_dataset('radial',80,29)
        xx,yy=make_dataset('shuffled',80,29)
        np.testing.assert_array_equal(x,xx)
        self.assertEqual(int(y.sum()),int(yy.sum()))
        self.assertFalse(np.array_equal(y,yy))

    def test_end_to_end_returns_all_methods_and_valid_metrics(self):
        rows=evaluate('xor',80,11)
        self.assertEqual(set(row['model'] for row in rows),set(model_specs()))
        for row in rows:
            for metric in ('accuracy','balanced_accuracy','f1'):
                self.assertTrue(0 <= row[metric] <= 1)
            self.assertEqual(row['n_train']+row['n_test'],80)
            self.assertEqual(row['n_test'],20)
            self.assertIn('best_params',row)

if __name__=='__main__': unittest.main()
