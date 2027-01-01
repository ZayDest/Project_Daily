import unittest
from temporal import Doc, Query, resolve, rank, experiment, fixture

class ResolverTests(unittest.TestCase):
    def setUp(self):
        self.old=Doc("old","studio","limit",5,1,1,10,1,"set")
        self.new=Doc("new","studio","limit",7,5,10,None,1,"set")
        self.q=Query("studio","limit",9,9)
    def test_future_effective(self):
        self.assertEqual(resolve([self.old,self.new],self.q),("answer",5,("old",)))
    def test_boundary(self):
        self.assertEqual(resolve([self.old,self.new],Query("studio","limit",10,10)),("answer",7,("new",)))
    def test_future_publication(self):
        correction=Doc("future","studio","limit",3,20,1,10,2,"set")
        self.assertEqual(resolve([self.old,correction],self.q),("answer",5,("old",)))
    def test_correction(self):
        correction=Doc("correction","studio","limit",3,8,1,10,2,"set")
        self.assertEqual(resolve([correction,self.old],self.q),("answer",3,("correction",)))
    def test_scope(self):
        other=Doc("other","gallery","limit",5,2,1,10,3,"set")
        self.assertEqual(resolve([other,self.old],self.q),("answer",5,("old",)))
    def test_conflict(self):
        conflict=Doc("conflict","studio","limit",9,3,1,10,1,"set")
        self.assertEqual(resolve([self.old,conflict],self.q),("conflict",None,("conflict","old")))
    def test_agreement(self):
        agree=Doc("agree","studio","limit",5,3,1,10,1,"set")
        self.assertEqual(resolve([self.old,agree],self.q),("answer",5,("agree","old")))
    def test_withdrawal(self):
        stop=Doc("stop","studio","limit",None,4,1,10,2,"withdraw")
        self.assertEqual(resolve([self.old,stop],self.q),("withdrawn",None,("stop",)))
    def test_missing(self):
        self.assertEqual(resolve([self.old],Query("studio","limit",0,9)),("missing",None,()))
    def test_rank(self):
        self.assertEqual(rank([self.old],self.q)[0].id,"old")
    def test_fixture_oracle(self):
        for docs, q, expected, scenario in fixture(0):
            with self.subTest(scenario=scenario): self.assertEqual(resolve(docs,q),expected)
    def test_experiment_determinism(self):
        self.assertEqual(experiment(2),experiment(2))
        self.assertEqual(experiment(2)["n_cases"],24)

if __name__ == "__main__": unittest.main()
