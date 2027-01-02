import unittest
import numpy as np
from benchmark import generate, swap, metrics, train, evaluate

class AuditTests(unittest.TestCase):
    def test_reproducible(self):
        a=generate(20,.8,3); b=generate(20,.8,3)
        for x,y in zip(a,b): np.testing.assert_array_equal(x,y)
    def test_balance(self):
        x,y,c=generate(100,.9,7)
        self.assertEqual(x.shape,(100,16,16,3))
        self.assertEqual(y.sum(),50)
        self.assertEqual((y==c).sum(),90)
    def test_reversal(self):
        _,y,c=generate(100,.1,7)
        self.assertEqual((y==c).sum(),10)
    def test_color_swap(self):
        x,_,_=generate(20,.5,7)
        np.testing.assert_array_equal(swap(swap(x)),x)
        np.testing.assert_allclose(swap(x).mean(-1),x.mean(-1),atol=1e-12)
    def test_validation(self):
        for n,p in [(3,.5),(20,-.1),(20,1.1)]:
            with self.assertRaises(ValueError): generate(n,p,1)
    def test_metrics(self):
        y=np.array([0,0,1,1]); c=np.array([0,1,0,1])
        m=metrics(y,c,np.array([0,1,1,1]),np.array([0,0,1,0]))
        self.assertAlmostEqual(m['accuracy'],.75)
        self.assertEqual(m['worst_group_accuracy'],0)
        self.assertAlmostEqual(m['counterfactual_flip_rate'],.5)
    def test_gray_invariance(self):
        x,y,c=generate(100,.9,3); model=train(x,y,'gray')
        m=evaluate(model,x,y,c,'gray')
        self.assertEqual(m['counterfactual_flip_rate'],0)
    def test_augmented_shape(self):
        x,y,c=generate(100,.9,3); model=train(x,y,'paired')
        self.assertEqual(evaluate(model,x,y,c,'paired')['n'],100)
if __name__=='__main__': unittest.main()
