"""Independent implementation of the leading finite-copy objective on a time grid.
No saved rate data are used as inputs. Time units and rates follow Figures 2-3.
"""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, root
from endpoint_tests import T,B,H,a,arc,full,C,run,pulse,ROOT
from grid import beta

class Problem:
    def __init__(self,lam,theta,n,instant=False):
        self.lam,self.theta,self.n,self.instant=lam,theta,n,instant
        self.d=T/n
        x,g=leggauss(8)
        self.u,self.g=self.d*(1+x)/2,g/2
        self.w=np.exp(-lam*(T-self.d*np.arange(n)[:,None]-self.u))

    def evaluate(self,h,hess=False):
        # For rate c, Y'=1-(c+h)Y and Z'=(c+h)Z-w*(1+theta*h/beta).
        n,d,u,g,w=self.n,self.d,self.u,self.g,self.w
        mu=self.theta/beta
        factor=1+mu*h
        def term(c):
            r=h+c
            q=r-self.lam
            def path(rate,x,source,reverse):
                E=np.exp(-rate*d)
                G=-np.expm1(-rate*d)*source/rate
                y=np.zeros(n+1)
                for i in (range(n-1,-1,-1) if reverse else range(n)):
                    if reverse:y[i]=E[i]*y[i+1]+G[i]
                    else:y[i+1]=E[i]*y[i]+G[i]
                base=y[1:] if reverse else y[:-1]
                R=rate[:,None]
                e=np.exp(-R*x)
                val=base[:,None]*e-source[:,None]*np.expm1(-R*x)/R
                if not hess:return val,None
                dv=-x*base[:,None]*e+source[:,None]*(R*x*e+np.expm1(-R*x))/R**2
                return val,dv
            Y,dY=path(r,u,np.ones(n),False)
            Z,dZ=path(q,d-u,factor,True)
            value=d*(factor@((Y*w)@g))
            grad=d*((Y*w*(mu-Z))@g)
            if not hess:return value,grad
            assert mu==0
            # Cross-bin second derivatives factor at the two interior bin edges.
            left=d*((Y*np.exp(-r[:,None]*(d-u)))@g)
            right=d*((w*Z*np.exp(-r[:,None]*u))@g)
            decay=np.exp(-d*np.cumsum(r))
            upper=np.triu(np.outer(left/decay,right*np.r_[1.,decay[:-1]]),1)
            mat=upper+upper.T
            np.fill_diagonal(mat,-d*(((dY*Z+Y*dZ)*w)@g))
            return value,grad,mat
        x=term(a)
        if self.instant:return x
        return tuple(i-j for i,j in zip(x,term(a+beta)))

    def warm(self):
        x0=np.full(self.n,B/T)
        def f(h):
            x,g=self.evaluate(h)
            return x/self.d,g/self.d
        result=minimize(f,x0,jac=True,bounds=[(0.,H)]*self.n,method='SLSQP',
            constraints={'type':'ineq','fun':lambda x:B/self.d-x.sum(),
                         'jac':lambda x:-np.ones_like(x)},
            options={'ftol':1.e-11,'maxiter':600})
        return result.x

    def solve(self):
        if self.theta:
            h=self.warm()
            # Refine the off-bound rates and the multiplier. In these three
            # examples the upper budget constraint is active. Reject results
            # failing the full inequality-constrained first-order conditions.
            free=(h>1.e-6)&(h<H-1.e-6)
            h[~free]=np.where(h[~free]>H/2,H,0.)
            def equations(x):
                trial=h.copy()
                trial[free]=x[:-1]
                return np.r_[self.evaluate(trial)[1][free]+x[-1],trial.sum()-B/self.d]
            res=root(equations,np.r_[h[free],-self.evaluate(h)[1][free].mean()],tol=1.e-10)
            assert max(abs(res.fun))<1.e-9
            h[free]=res.x[:-1]
            return h
        coarse=Problem(self.lam,0,100,self.instant).warm()
        h=np.repeat(coarse,self.n//100)
        # Primal-dual active-set iteration. KKT signs are checked on exit.
        def free(x):return (x>1.e-7)&(x<H-1.e-7)
        mask=free(h)
        h[~mask]=np.where(h[~mask]>H/2,H,0.)
        h[mask]+=(B/self.d-h.sum())/mask.sum()
        for i in range(150):
            v,g,D=self.evaluate(h,True)
            local=D[np.ix_(mask,mask)]
            r=-g[mask]
            W=np.linalg.solve(local,np.c_[r,np.ones(len(r))])
            k=(W[:,0].sum()+h.sum()-B/self.d)/W[:,1].sum()
            p=np.zeros_like(h)
            p[mask]=W[:,0]-k*W[:,1]
            ratio=np.full(self.n,np.inf)
            pos=p>1.e-11
            neg=p<-1.e-11
            ratio[pos]=(H-h[pos])/p[pos]
            ratio[neg]=-h[neg]/p[neg]
            j=ratio.argmin()
            if ratio[j]<=1.:
                h+=max(0.,ratio[j])*p
                h[j]=H if p[j]>0 else 0.
                mask[j]=False
                continue
            h+=p
            if np.max(abs(p))>1.e-8:continue
            wrong=np.where(mask,0.,np.where(h==0,-g-k,g+k))
            if wrong.max()<1.e-11:return h
            mask[wrong.argmax()]=True
        raise RuntimeError(('convergence',self.lam))

def bins(h):
    return list(zip(T*np.arange(1,len(h)+1)/len(h),h))

def checked(lam,theta=0,instant=False):
    p=Problem(lam,theta,100 if theta else 400,instant)
    h=p.solve()
    v,g=p.evaluate(h)
    phi=-g/p.d
    assert np.all((h>=0)&(h<=H)) and abs(h.sum()*p.d-B)<1.e-9
    assert min(phi[h>0])>0 and max(phi[h<H])-min(phi[h>0])<1.e-8
    assert v<=p.evaluate(np.full(p.n,B/T))[0]+1.e-10
    return h

def derivative_checks():
    # A centered direction test checks both the direct cost of repair for
    # theta=1 and the rate dependence of the forward states for both cases.
    rng=np.random.default_rng(432)
    for theta,instant in [(0,False),(0,True),(1,False)]:
        p=Problem(-.1,theta,100,instant)
        h=rng.uniform(.04,.16,100)
        d=rng.uniform(-1,1,100)
        eps=1.e-5
        u,up=p.evaluate(h+eps*d)
        v,vp=p.evaluate(h-eps*d)
        np.testing.assert_allclose((u-v)/(2*eps),p.evaluate(h)[1]@d,rtol=1.e-7,atol=1.e-8)
        if not theta:
            Q=p.evaluate(h,True)[2]
            np.testing.assert_allclose((up-vp)/(2*eps),Q@d,rtol=1.e-6,atol=1.e-8)

def write_rates(theta,key,h):
    t=np.repeat(np.linspace(0,T,len(h)+1),2)[1:-1]
    np.savetxt(ROOT/f'data_fig2_th{theta}_{key}.dat',np.c_[t,np.repeat(h,2)],
               fmt=('%.5f','%.9f'),header='t h',comments='')

def main():
    derivative_checks()
    rows=['lamM early cent late const term old']
    for j in range(-6,7):
        lam=j/40
        h=checked(lam)
        m=run(0,lam,bins(h))[2]
        alt=[run(0,lam,pulse(s,d))[2] for s,d in [(0,10),(5,10),(10,10),(0,20),(15,5)]]
        if j==-6:
            # The unrestricted instantaneous-copy arc exceeds the cap here.
            alt.append(run(0,lam,bins(checked(lam,instant=True)))[2])
        else:
            parts=arc(lam)
            alt.append(10000*(C@full(lam,0,parts)))
        rows.append(f'{lam:.3f} '+' '.join(f'{100*(x/m-1):.3f}' for x in alt))
        if j in (-4,0,4):
            key={-4:'driver',0:'neutral',4:'del'}[j]
            write_rates(0,key,h)
            write_rates(1,key,checked(lam,1))
            t=np.linspace(0,T,801)
            start,end,rate=parts[1]
            y=[rate(x) if start<=x<=end else 0. for x in t]
            np.savetxt(ROOT/f'data_fig2_old_{key}.dat',np.c_[t,y],
                       fmt='%.5f',header='t h',comments='')
    (ROOT/'data_fig3a_sweep.dat').write_text('\n'.join(rows)+'\n')
    print('Generated the nine Figure 2 curves and 13 Figure 3A rows.')
    print('Grid optimality checked for theta=0. For theta=1 only stationarity was checked.')

if __name__=='__main__':
    main()
