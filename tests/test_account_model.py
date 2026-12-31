"""Tests use fabricated account aggregates, not FERMI records."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from fermi_sg.reference_profile import account_profile
from fermi_sg.account_model import (fit_account_model,informed_population,model_digest,
    validate_account_model,compare_population,marginal_sample,NUMERIC,BINARY)
from run import run
from validate_release import verify

CONFIG=json.loads((Path(__file__).resolve().parents[1]/"config/default.json").read_text())

def fixture():
    rng=np.random.default_rng(42);rows=[]
    for group in ("human","bot"):
        for i in range(300):
            a=int(rng.lognormal(6 if group=="human" else 4,1.3));b=int(rng.lognormal(5,1.2))
            rows.append({"id":f"{group}{i}","account_type":group,
                         "followers_count":str(a),"friends_count":str(b),
                         "average_tweets_per_day":str(round(rng.lognormal(.5,1),3)),
                         "account_age_days":str(int(rng.uniform(100,3000))),
                         "description":"yes" if rng.random()<.7 else "",
                         "lang":"yes" if rng.random()<.9 else "",
                         "location":"yes" if rng.random()<.5 else "",
                         "geo_enabled":"true" if rng.random()<.4 else "false"})
    return {"account_reference":account_profile(rows),"source_files":[]}

class AccountModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile=fixture();cls.model=fit_account_model(cls.profile,17,2000)

    def test_fit_deterministic_valid_correlation(self):
        other=fit_account_model(self.profile,17,2000)
        self.assertEqual(model_digest(other),model_digest(self.model))
        validate_account_model(self.model)
        for group in ("human","bot"):
            r=np.array(self.model["classes"][group]["latent_correlation"])
            self.assertTrue(np.all(np.linalg.eigvalsh(r)>0))
            np.testing.assert_allclose(np.diag(r),1)

    def test_sampling_repeatable_and_valid(self):
        a=informed_population(400,np.random.default_rng(222),CONFIG,"test",self.model)
        b=informed_population(400,np.random.default_rng(222),CONFIG,"test",self.model)
        self.assertEqual(a,b);self.assertEqual(len({r["account_id"] for r in a}),400)
        for r in a:
            self.assertTrue(all(r[k]>=0 for k in NUMERIC))
            self.assertTrue(all(r[k] in (0,1) for k in BINARY))
            self.assertGreaterEqual(r["account_age_days"],1)
        result=compare_population(a,self.profile)
        self.assertEqual(set(result),{"human","bot"})

    def test_marginal_zero_and_cap(self):
        m={"zero_fraction":.3,"probability_knots":[.3,.5,.99,1.0],
           "log1p_value_knots":np.log1p([1,4,50,50]).tolist(),
           "minimum_positive":1.,"upper_bound":50.,"integer":True}
        x=marginal_sample([0,.30,.31,.50,.99,.999],m)
        self.assertEqual(x[0],0);self.assertEqual(x[1],0)
        self.assertGreaterEqual(x[2],1);self.assertEqual(x[3],4);self.assertEqual(x[-1],50)

    def test_informed_pipeline_and_provenance(self):
        c={**CONFIG,"n_posts":48,"n_accounts":28,"n_cascades":3,"model_training_accounts":500}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"out"
            s=run(c,root,False,account_model=self.model)
            self.assertEqual(s["edges"],45)
            self.assertEqual(verify(root)["status"],"PASS")
            cfg=json.loads((root/"config.json").read_text())
            self.assertEqual(cfg["population_model"]["sha256"],model_digest(self.model))
            with self.assertRaisesRegex(ValueError,"requires --account-model"):
                run(cfg,Path(d)/"wrong",False)

if __name__=="__main__":unittest.main()
