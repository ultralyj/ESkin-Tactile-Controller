import unittest

import numpy as np

from .lift_prefix import GROUPS,qualified


class TestPrefix(unittest.TestCase):
    def test_physical_window(self):
        size=(60,10)
        z={k:np.zeros(size,bool) for k in ["done","tipped","chassis_hit_50hz","dropped"]}
        z["height_m"]=np.full(size,.08)
        z["wrist_end_N"]=np.zeros(size)
        v=z["armor_impulse_Ns"]=np.zeros((*size,len(GROUPS),2))
        v[:,:,:2,:]=1.
        z["done"][10,1]=True
        z["tipped"][9,2]=True
        z["wrist_end_N"][4,3]=1.
        z["chassis_hit_50hz"][4,4]=True
        z["dropped"][23,5]=True
        v[10,6,GROUPS.index("ground"),0]=1.
        v[9,7,0,1]=-1.
        z["tipped"][26,8]=True
        v[:10,9,1,0]=0.
        self.assertEqual(qualified(z),[(0,25),(7,35),(8,25),(9,35)])


if __name__=="__main__":
    unittest.main()
