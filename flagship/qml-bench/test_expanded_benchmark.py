import unittest
import numpy as np
from benchmark import evaluate, model_specs, summarize
from expanded_benchmark import expanded_specs, paired_deltas, SEEDS

class ExpandedTests(unittest.TestCase):
    def test_original_default_registry_unchanged(self):
        self.assertEqual(set(model_specs()), {"linear_svc","rbf_svc","product_phase","pairwise_phase"})
    def test_poly_grid(self):
        p=expanded_specs()["poly2_svc"]
        self.assertEqual(p["svc__degree"],[2])
        self.assertEqual(p["svc__coef0"],[1.])
        self.assertEqual(len(p["svc__C"])*len(p["svc__gamma"]),9)
    def test_prespecified_fresh_seeds(self):
        self.assertEqual(SEEDS,tuple(range(1000,1030)))
        self.assertFalse(set(SEEDS)&{11,29,53})
    def test_evaluate_shared_n(self):
        specs=expanded_specs()
        rows=evaluate("xor",80,1000,specs=specs)
        self.assertEqual({r["model"] for r in rows},set(specs))
        self.assertEqual(len(summarize(rows,specs=specs)),5)
        self.assertEqual({(r["n_train"],r["n_test"]) for r in rows},{(60,20)})
    def test_paired_deltas_alignment_and_reproducibility(self):
        rows=[dict(dataset="xor",seed=i,model=m,balanced_accuracy=a) for i,m,a in
              [(1,"a",.7),(2,"a",.6),(2,"b",.5),(1,"b",.5)]]
        x=paired_deltas(rows,[("a","b")],bootstrap=1000)
        self.assertAlmostEqual(x[0]["mean_delta"],.15)
        self.assertEqual(x,paired_deltas(list(reversed(rows)),[("a","b")],bootstrap=1000))
    def test_reject_duplicate_or_missing_pair(self):
        rows=[dict(dataset="xor",seed=1,model="a",balanced_accuracy=.6)]
        with self.assertRaises(ValueError): paired_deltas(rows,[("a","b")])
        with self.assertRaises(ValueError): paired_deltas(rows+rows,[("a","b")])
if __name__=="__main__": unittest.main()
