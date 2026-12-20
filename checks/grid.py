"""Check the Figure 2A controls against the finite-dimensional convex problem."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from endpoint_tests import reference,T,B,H,a
beta=.2375

def marginal(h,lam,nodes=8):
    """Return bin means of Phi and the normalized mutation objective K."""
    n=len(h)
    d=T/n
    u,g=leggauss(nodes)
    u=d*(1+u)/2
    g=g/2
    w=np.exp(-lam*(T-d*np.arange(n)[:,None]-u))
    def solve(c):
        r=h+c
        q=r-lam
        def curve(r,x,reverse):
            # Propagate the affine map across entire bins and then within bins.
            E=np.exp(-r*d)
            G=-np.expm1(-r*d)/r
            y=np.zeros(n+1)
            for i in (range(n-1,-1,-1) if reverse else range(n)):
                if reverse:y[i]=E[i]*y[i+1]+G[i]
                else:y[i+1]=E[i]*y[i]+G[i]
            v=y[1:] if reverse else y[:-1]
            z=-r[:,None]*x
            return np.exp(z)*v[:,None]-np.expm1(z)/r[:,None]
        Y=curve(r,u,False)
        Z=w*curve(q,d-u,True)
        return (Y*Z)@g, d*((Y*w)@g).sum()
    ph,j=solve(a)
    delayed,k=solve(a+beta)
    return ph-delayed,j-k

def audit(h,lam):
    """Maximize the linearized benefit at h over controls on the same grid."""
    phi,v=marginal(h,lam)
    d=T/len(h)
    assert np.all((h>=0)&(h<=H)) and abs(d*h.sum()-B)<1.e-11
    assert np.min(phi)>0 and abs(B/H/d-round(B/H/d))<1.e-10
    # Every rate that can be increased must have Phi <= kappa, and every
    # rate that can be decreased must have Phi >= kappa, at a grid optimum.
    lower=max(phi[h<H])
    upper=min(phi[h>0])
    threshold=(lower+upper)/2
    best=np.argsort(-phi)[:round(B/H/d)]
    gap=d*(H*phi[best].sum()-phi@h)
    return v,threshold,max(0.,(lower-upper)/2),gap

def refine(h,lam,kappa):
    """Solve the free-bin equations. Check all active inequalities afterwards."""
    from scipy.optimize import root
    free=np.where((h>0)&(h<H))[0]
    def equations(x):
        trial=h.copy()
        trial[free]=x[:-1]
        return np.r_[marginal(trial,lam)[0][free]-x[-1],trial.sum()-B*len(h)/T]
    ans=root(equations,np.r_[h[free],kappa],tol=1.e-10)
    assert np.max(np.abs(ans.fun))<1.e-9
    trial=h.copy()
    trial[free]=ans.x[:-1]
    v,threshold,residual,gap=audit(trial,lam)
    assert threshold>0 and residual<1.e-9 and abs(gap)<1.e-9
    return v,residual

if __name__=='__main__':
    print("Figure 2A, 400 bins, normalized leading objective K.")
    for key,lam in [('driver',-.1),('neutral',0.),('del',.1)]:
        data=np.array(reference(0,key))
        h=data[:,1]
        assert len(h)==400 and np.max(abs(data[:,0]-np.arange(1,401)*T/400))<1.e-11
        p,v=marginal(h,lam)
        p2,v2=marginal(h,lam,16)
        assert np.max(abs(p-p2))<1.e-11 and abs(v-v2)<1.e-11
        value,kappa,raw,gap=audit(h,lam)
        assert 0<=gap<value
        relative=gap/(value-gap)
        assert relative<1.e-6
        optimum,res=refine(h,lam,kappa)
        assert -1.e-10<=value-optimum<=gap+1.e-10
        print(f"{key}: K={value:.9f}, max marginal residual={raw:.3g}, "
              f"upper estimate of relative loss={relative:.3g}, "
              f"refined K={optimum:.9f}, refined residual < 1e-9")
