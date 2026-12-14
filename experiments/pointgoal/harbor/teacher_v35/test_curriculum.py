"""v3.5.10. Contract tests for stage scores and masked PPO."""
import unittest
import torch
from .sim import metrics
from .policy import Trainer, ppo, DIM, control, pad_response


def synthetic():
    y = torch.zeros((100,2))
    a = torch.zeros(100,2,9,2)
    a[:,:,:2] = .1
    return dict(steps=torch.tensor([100,95]),armor_impulse_Ns=a,height_m=y+.1,
                speeds=torch.zeros(100,2,4),forearm_N=torch.ones(100,2,2),
                fresh=((torch.arange(1,101)*10//25)>(torch.arange(100)*10//25))[:,None].expand(-1,2),
                dropped=y.bool(),tipped=y.bool(),wrist_end_N=y,chassis_hit_50hz=y.bool(),
                error_m=y+.015)


class Contracts(unittest.TestCase):
    def test_exposure(self):
        d = synthetic()
        d["forearm_N"][:20,0,1] = 0
        d["armor_impulse_Ns"][20:45,1] = 0
        v = metrics(d,1,"contact")
        self.assertEqual(v["samples"].tolist(),[40,38])
        self.assertEqual(v["both"].tolist(),[32,28])
        self.assertEqual(v["skin80"].tolist(),[True,False])

    def test_no_load(self):
        d = synthetic()
        d["height_m"][:] = 0
        self.assertFalse(metrics(d,2,"steady")["skin80"].any())

    def test_skin_credit(self):
        d = synthetic()
        d["height_m"][:20] = .01
        d["forearm_N"][20:] = 0
        a = metrics(d,1,"loaded_pad")
        d["forearm_N"][:] = 0
        b = metrics(d,1,"loaded_pad")
        torch.testing.assert_close(a["reward"],b["reward"])
        d["forearm_N"][20:] = 1
        c = metrics(d,1,"loaded_pad")
        self.assertTrue((c["reward"] > b["reward"]).all())
        self.assertTrue(c["paired_tail"].all())

    def test_sustained(self):
        d = synthetic()
        ticks = torch.where(d["fresh"][:,0])[0]
        d["forearm_N"].zero_()
        d["forearm_N"][ticks[[1,2,3]]] = 1
        consecutive = metrics(d,1,"sustained")
        d["forearm_N"].zero_()
        d["forearm_N"][ticks[[1,3,5]]] = 1
        separate = metrics(d,1,"sustained")
        self.assertTrue((consecutive["both"]==3).all())
        torch.testing.assert_close(consecutive["both"],separate["both"])
        torch.testing.assert_close(consecutive["reward"]-separate["reward"],torch.full((2,),4.))

    def test_loaded_transition_and_feedback(self):
        obs = dict(armor_profile=torch.zeros(3,6), context=torch.zeros(3,34))
        obs["context"][:,2] = 1
        obs["context"][:,3] = torch.tensor([0,.5,1.])
        arms = torch.tensor([[0.,0,0,0, .1,.02,0,-.3]]).expand(3,-1)
        force = torch.tensor([[0.,0],[1.,0],[1.,1]])
        self.assertTrue((pad_response(force).diff()>0).all())
        squeeze = torch.tensor([[.005,.03,.008]]).expand(3,-1)
        def run(ablate,age=40):
            return control(lambda v:v["armor_profile"],obs,torch.full((3,),age),
                           {1:arms,2:squeeze},force,3,torch.ones(3),ablate)
        off = run(True)
        torch.testing.assert_close(off[:,1],torch.tensor([0.,.05,.1]))
        torch.testing.assert_close(off[:,2],torch.tensor([0.,.025,.05]))
        torch.testing.assert_close(off[:,3],torch.tensor([0.,-.0025,-.005]))
        self.assertTrue((run(False)[1:,3]>off[1:,3]).all())
        self.assertFalse(run(False,-1).any())
        self.assertFalse(obs["armor_profile"].any())

    def test_late_pose(self):
        x = torch.ones(4,14)
        head = Trainer("cpu",33,2,.4,.0004,width=5)
        self.assertEqual(head.policy(x).shape,(4,5))
        obs = dict(armor_profile=torch.zeros(4,6),context=torch.ones(4,34),
                   grasp_adjust=torch.zeros(4,15))
        obs["grasp_adjust"][:,12] = torch.tensor([0.,.0625,.1,.1])
        z = torch.tensor([[0.,0.,0.,-.04,-.20]]).expand(4,-1)
        force = torch.ones(4,2)
        def run(z,off):
            return control(lambda v:v["armor_profile"],obs,torch.tensor([50,50,50,-1]),
                           {2:z},force,3,torch.ones(4),off)
        off = run(z,True)
        torch.testing.assert_close(off[:,1],torch.tensor([0.,-.02,-.04,0.]))
        torch.testing.assert_close(off[:,4],torch.tensor([0.,-.10,-.20,0.]))
        self.assertTrue((run(z,False)[1:3,1]>off[1:3,1]).all())
        torch.testing.assert_close(run(z[:,:3],False),run(torch.zeros_like(z),False))

    def test_transport_control(self):
        obs = dict(armor_profile=torch.zeros(4,6),context=torch.ones(4,34),
                   proprio=torch.zeros(4,14))
        obs["context"][3,4] = 0
        grasp = torch.tensor([[0.,0.,.004]]).expand(4,-1)
        motion = torch.tensor([[1.,1.,0.,.006,.25]]).expand(4,-1)
        def run(z,off):
            return control(lambda v:torch.cat((v["armor_profile"],torch.ones(4,8)),1),
                           obs,torch.tensor([155,205,255,255]),{2:grasp,3:z},torch.ones(4,2),
                           3,torch.ones(4),off)
        torch.testing.assert_close(run(motion,True)[:,3],torch.tensor([0.,-.003,-.006,0.]))
        torch.testing.assert_close(run(motion,False)[:,3],torch.tensor([.004,-.0005,-.005,.004]))
        torch.testing.assert_close(run(motion[:,:3],False)[:,3],torch.full((4,),.004))

    def test_carried_pose(self):
        obs = dict(armor_profile=torch.zeros(4,6),context=torch.ones(4,34),
                   proprio=torch.zeros(4,14),grasp_adjust=torch.zeros(4,15))
        obs["grasp_adjust"][:,12] = torch.tensor([.20,.04,.20,.20])
        obs["context"][3,4] = 0
        z = torch.tensor([[1.,1.,0.,0.,1.,-.02,-.01,-.11]]).expand(4,-1)
        def run(z,off):
            return control(lambda v:torch.cat((v["armor_profile"],torch.ones(4,8)),1),
                           obs,torch.tensor([155,255,255,255]),{3:z},torch.ones(4,2),
                           3,torch.ones(4),off)
        delta = run(z,True)-run(z[:,:5],True)
        torch.testing.assert_close(delta[[0,1,3]],torch.zeros(3,14))
        torch.testing.assert_close(delta[2,[1,2,4]],z[2,5:])
        torch.testing.assert_close(run(z,False)[2,[1,2,4]],.8*z[2,5:])
        self.assertEqual(Trainer("cpu",55,3,.5,.0004,width=8).policy(torch.ones(2,14)).shape,(2,8))

    def test_transport_credit(self):
        d = synthetic()
        d["error_m"][:] = torch.linspace(.4,.1,100)[:,None]
        d["speeds"][:,:,0] = .04
        d["forearm_N"][:,1] = 0
        bonus = metrics(d,3,"transport")["reward"]-metrics(d,3,"carry")["reward"]
        self.assertGreater(bonus[0],bonus[1])
        d["error_m"][:] = .4
        torch.testing.assert_close(metrics(d,3,"transport")["reward"],metrics(d,3,"carry")["reward"])

    def test_supported_progress(self):
        d = synthetic()
        d["error_m"][:] = .2
        d["armor_impulse_Ns"][60:] = 0
        a = metrics(d,3,"carry")
        d["error_m"][70:] = .06
        b = metrics(d,3,"carry")
        torch.testing.assert_close(a["reward"],b["reward"])

    def test_settle_smoothing(self):
        obs = dict(armor_profile=torch.zeros(3,6),context=torch.ones(3,34),
                   armor_trim=torch.ones(3,31),proprio=torch.zeros(3,14))
        obs["context"][2,4] = 0
        z = torch.tensor([[.1,.6,0.,0.,.7,-.2]]).expand(3,-1)
        def run(z):
            return control(lambda v:torch.cat((v["armor_trim"][:,3:4],torch.ones(3,13)),1),
                           obs,torch.full((3,),222),{4:z},torch.ones(3,2),4,
                           torch.tensor([.01,.2,.01]))
        cmd = run(z)
        torch.testing.assert_close(cmd[0,[0,1,12]],torch.tensor([.24,.3,.4]))
        torch.testing.assert_close(cmd[1:],torch.ones(2,14))
        torch.testing.assert_close(cmd[:,12:],run(z[:,:4])[:,12:])
        torch.testing.assert_close(obs["armor_trim"],torch.ones(3,31))
        self.assertEqual(Trainer("cpu",11,4,.5,.0004,width=6).policy(torch.ones(2,14)).shape,(2,6))

    def test_settle_peaks(self):
        d = synthetic()
        d["speeds"][85,:,2] = torch.tensor([.04,.15])
        score = metrics(d,4,"settle")
        self.assertFalse(score["tail"].any())
        self.assertGreater(score["reward"][0],score["reward"][1])
        d["speeds"][96:,1,2] = 2.
        torch.testing.assert_close(metrics(d,4,"settle")["reward"],score["reward"])

    def test_ppo(self):
        for stage in range(1,5):
            model = Trainer("cpu",11,stage,.4,.0006)
            x = torch.randn(128,DIM)
            with torch.inference_mode():
                mu = model.policy(x)
                raw = mu+torch.randn_like(mu)*.4
                lp = ppo.log_prob(raw,mu,model.policy.log_std)
            r = model.learn(x,raw.clone(),lp.clone(),raw[:,0].clone())
            self.assertEqual(r["actor_steps"],9)
            self.assertGreater(r["grad"],0)


if __name__=="__main__":
    unittest.main()
