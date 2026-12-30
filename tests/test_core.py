import unittest
import numpy as np
from splitproof.core import evaluate, make_model

class LeakageAuditTests(unittest.TestCase):
    def test_pipeline_fits_scaler_only_to_training_rows(self):
        x=np.array([[0.],[1.],[100.],[101.]])
        y=np.array([0,1,0,1])
        model=make_model(); model.fit(x[:2],y[:2])
        self.assertEqual(model.named_steps["scale"].mean_[0], .5)
        self.assertNotEqual(model.named_steps["scale"].mean_[0], x.mean())

    def test_subject_split_has_no_group_overlap_and_row_split_does(self):
        y=np.tile([0,1,0,1],8); groups=np.repeat(np.arange(8),4)
        x=np.column_stack([y + groups*.01, groups.astype(float)])
        out=evaluate(x,y,groups,seeds=[2,5])
        self.assertTrue(all(run["shared_subjects"] == 0 for run in out["subject"]["runs"]))
        self.assertTrue(all(run["shared_subjects"] > 0 for run in out["row"]["runs"]))

    def test_seed_count_and_reported_variance_are_deterministic(self):
        y=np.tile([0,1,0,1],8); groups=np.repeat(np.arange(8),4)
        x=np.column_stack([y + groups*.01, groups.astype(float)])
        a=evaluate(x,y,groups,seeds=[2,5]); b=evaluate(x,y,groups,seeds=[2,5])
        self.assertEqual(a,b)
        self.assertEqual(len(a["row"]["runs"]),2)
        self.assertGreaterEqual(a["subject"]["accuracy"]["variance"],0)

if __name__ == "__main__": unittest.main()
