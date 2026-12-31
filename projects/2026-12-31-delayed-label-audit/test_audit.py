import unittest
from audit import Row, audit, simulate, experiment

class TestAudit(unittest.TestCase):
    def setUp(self):
        self.rows = [
            Row("1","A",-21,-20,True), Row("2","A",-20,-19,True),
            Row("3","B",-19,-18,False), Row("4","B",-14,5,True),
            Row("5","A",-7,-6,True), Row("6","A",-6,-5,True),
            Row("7","A",-5,-4,True), Row("8","B",-4,2,False)]
    def test_fixed_mature_cohort_and_bounds(self):
        a=audit(self.rows, as_of=0, cohort_cutoff=-14)
        self.assertEqual((a["eligible"],a["labeled"],a["covered"]),(4,3,2))
        self.assertAlmostEqual(a["observed"],2/3)
        self.assertEqual((a["lower"],a["upper"]),(.5,.75))
        self.assertEqual(a["decision"],"below")
    def test_future_outcome_cannot_change_asof(self):
        a=audit(self.rows,0,-14)
        changed=list(self.rows); changed[3]=Row("4","B",-14,5,False)
        self.assertEqual(a,audit(changed,0,-14))
    def test_outcomes_on_cutoff_included_and_cohort_frozen(self):
        a=audit(self.rows,5,-14)
        self.assertEqual((a["eligible"],a["labeled"],a["covered"]),(4,4,3))
        self.assertEqual((a["lower"],a["upper"]),(.75,.75))
    def test_no_labels_and_empty_cohort(self):
        a=audit([Row("1","A",-14,2,True)],0,-14)
        self.assertEqual((a["observed"],a["lower"],a["upper"],a["decision"]),(None,0,1,"pending"))
        a=audit([],0,-14)
        self.assertEqual((a["observed"],a["lower"],a["upper"],a["decision"]),(None,None,None,"no_data"))
    def test_segment_counts(self):
        a=audit(self.rows,0,-14)
        self.assertEqual((a["segments"]["B"]["eligible"],a["segments"]["B"]["labeled"]),(2,1))
        self.assertEqual(a["segments"]["B"]["upper"],.5)
    def test_duplicate_and_invalid_timestamp(self):
        with self.assertRaises(ValueError): audit(self.rows+[self.rows[0]],0,-14)
        with self.assertRaises(ValueError): audit([Row("1","A",-10,-11,True)],0,-14)
        with self.assertRaises(ValueError): audit(self.rows,0,1)
    def test_threshold_exact_and_pending(self):
        rows=[Row(str(i),"A",-14,-13 if i<17 else 1,True) for i in range(20)]
        self.assertEqual(audit(rows,0,-14)["decision"],"at_or_above")
        rows[0]=Row("0","A",-14,-13,False)
        self.assertEqual(audit(rows,0,-14)["decision"],"pending")
    def test_reproducible_and_bounds_contain_oracle(self):
        for scenario in ["stable_random","degraded_random","degraded_selective","stable_selective"]:
            a=simulate(11,scenario); self.assertEqual(a,simulate(11,scenario))
            early=audit(a,0,-14); later=audit(a,60,-14)
            self.assertEqual(early["eligible"],400)
            self.assertEqual(later["labeled"],400)
            self.assertLessEqual(early["lower"],later["observed"])
            self.assertGreaterEqual(early["upper"],later["observed"])
    def test_delay_regimes_hold_outcomes_fixed(self):
        a=simulate(17,"degraded_random"); b=simulate(17,"degraded_selective")
        self.assertEqual([(r.target_day,r.segment,r.covered) for r in a],
                         [(r.target_day,r.segment,r.covered) for r in b])
    def test_integration(self):
        r=experiment([0,1,2])
        self.assertEqual(len(r["scenarios"]),4)
        for row in r["scenarios"].values():
            self.assertEqual(row["cohorts"],3)
            self.assertEqual(row["bounds_violation_count"],0)
            self.assertEqual(sum(row["bound_decisions"].values()),3)

if __name__ == "__main__": unittest.main()
