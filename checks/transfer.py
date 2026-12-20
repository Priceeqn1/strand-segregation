"""Regenerate Figure 1 using the full class equations. Run with NumPy and SciPy."""
from pathlib import Path
import numpy as np
import check_strands as cs
from endpoint_tests import full, L, C, K, M, J, H, B, T

def draw():
    old=cs.U
    cs.U=.10
    try:
        # Starting from the terminal pulse, move its final d time units to t=0.
        def endpoint(d):
            intervals=[(0,d,H),(d,15,0.),(15,T-d,H),(T-d,T,0.)]
            assert abs(sum((b-a)*h for a,b,h in intervals)-B)<1.e-12
            return full(0.,1.,[(a,b,lambda t,v=h:v) for a,b,h in intervals if b>a])
        f0=endpoint(0.)
        slopes=100*H*np.array([f0[J+K==1].sum(),-cs.phi*(K*(M==0))@f0])
        diff=endpoint(1.e-5)-f0
        np.testing.assert_allclose(1.e7*np.array([L@diff,C@diff]),slopes,rtol=5.e-5)
        print("Initial slopes in percentage points per time unit:",slopes)
        data=[]
        for d in np.linspace(0,5,51):
            f=endpoint(d)
            data.append([d,100*(L@f),100*(C@f),100*((L*C)@f)])
            if d in (0,1,5):print("duration, lesion %, mutant %, both %:",*data[-1])
        arr=np.array(data)
        assert np.all(np.diff(arr[:,1])>0) and np.all(np.diff(arr[:,2])<0)
        np.savetxt(Path(__file__).resolve().parents[1]/'data_fig1_transfer.dat',arr,
                   fmt=['%.1f','%.8f','%.8f','%.8f'],header='delta lesion mutant both',comments='')
    finally:
        cs.U=old

if __name__=='__main__':
    draw()
