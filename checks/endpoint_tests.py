"""Regenerate the paired table and Figure 3B. Test the new derivative identities.
Run with NumPy and SciPy. The supplied Figure 2 candidates are inputs.
"""
from pathlib import Path
from math import exp, expm1
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import check_strands as cs
from check_strands import J,K,M,N,eps,phi,operators,run,pulse

ROOT=Path(__file__).resolve().parents[1]
T,B,H,a=20.,2.,.4,.2625
cs.ops={t:operators(t) for t in (0,1)}
L=(J+K>0).astype(float)
C=(M>0).astype(float)

def reference(theta,key):
    data=np.loadtxt(ROOT/f'data_fig2_th{theta}_{key}.dat',skiprows=1)
    assert np.allclose(data[1::2,1],data[::2,1])
    assert np.allclose(data[1:-1:2,0],data[2::2,0])
    ends,h=data[1::2].T
    widths=ends-data[::2,0]
    # Restore the budget after nine-decimal file rounding, keeping cap and zeros.
    mask=(h>1.e-4)&(h<H-1.e-4)
    assert abs(widths@h-B)<1.e-8
    adjustment=(B-widths@h)/widths[mask].sum()
    assert abs(adjustment)<1.e-8
    h[mask]+=adjustment
    assert h.min()>=0 and h.max()<=H and abs(widths@h-B)<1.e-11
    return list(zip(ends,h))

def arc(lam):
    z=lambda t:exp(-lam*(T-t)/2)
    G=lambda r,t:-expm1(-r*t)/r if r else t
    X=lambda t:z(t)*G(a,t)
    Q=lambda t:z(t)*G(a-lam,T-t)
    m=brentq(lambda t:X(t)-Q(t),0,T)
    A=a-lam/2
    def times(b):
        return brentq(lambda t:X(t)-b,0,m),brentq(lambda t:Q(t)-b,m,T)
    def budget(b):
        i,j=times(b)
        return z(j)*G(lam/2,j-i)/b-A*(j-i)
    b=brentq(lambda t:budget(t)-B,1e-5,min(X(m),Q(m))-1e-8)
    i,j=times(b)
    assert abs(budget(b)-B)<1.e-9
    assert 0<=min(z(i),z(j))/b-A<=max(z(i),z(j))/b-A<=H
    return [(0,i,lambda t:0.),(i,j,lambda t:z(t)/b-A),(j,T,lambda t:0.)]

def full(lam,theta,parts):
    dr,D=operators(theta)
    r=.95**(J+K)*(1-lam/(2*eps))**M
    g=eps*1.05**(J+K)*(1+lam/(2*eps))**M
    f=np.eye(N)[0]
    for start,end,h in parts:
        def rhs(t,x):
            return (g@x)/(r@x)*(dr@(r*x))-g*x+h(t)*(D@x)
        sol=solve_ivp(rhs,(start,end),f,method='DOP853',atol=2.e-15,rtol=2.e-12)
        assert sol.success
        f=sol.y[:,-1]
    assert abs(f.sum()-1)<1.e-10 and min(f)>-1.e-12
    return f

def table():
    lines=[]
    for key,lam in [('driver',-.1),('neutral',0.),('del',.1)]:
        vals=[]
        for t in (0,1):
            f=full(lam,t,arc(lam))
            rows=[run(t,lam,reference(t,key)),[B,0,10000*(C@f),0,10000*(L@f)]]
            rows.extend(run(t,lam,pulse(s,d)) for s,d in [(0,10),(5,10),(10,10),(0,20),(15,5)])
            assert all(abs(y[0]-B)<1.e-9 for y in rows)
            vals.append([(y[4],y[2],100*(y[2]/rows[0][2]-1)) for y in rows])
        if lines:lines.append(r'\addlinespace')
        for i,label in enumerate(['Reference','Instant copy','Early','Centered','Late','Constant','Terminal']):
            row=[f'${lam:.2f}$' if i==0 else '',label]
            for t in (0,1):
                l,m,gap=vals[t][i]
                row.extend([f'{l:.1f}',f'{m:.1f}',(f'{gap:+.1f}' if i else '---')])
            lines.append(' & '.join(row)+r' \\')
        if lam<0:
            for t in (0,1):
                x,y=vals[t][0],vals[t][-1]
                print('Driver',t,'lesion change %',100*(y[0]/x[0]-1),'mutation change %',y[2])
    lines.append(r'\bottomrule')
    (ROOT/'table_rows.tex').write_text('\n'.join(lines)+'\n')
    lines=['start mut lesions']
    for s in np.arange(0,10.25,.5):
        y=run(0,-.1,pulse(s,10))
        lines.append(f'{s:.2f} {y[2]:.6f} {y[4]:.6f}')
    (ROOT/'data_fig3b_trade.dat').write_text('\n'.join(lines)+'\n')
    print('Figure 3B endpoints',lines[1],lines[-1])

def transfer_tests():
    original=cs.U
    count=0
    for u in (.01,.4,.95):
        cs.U=u
        for theta in (.1,1.):
            p=theta*phi
            _,D=operators(theta)
            np.testing.assert_allclose(C@D,p*K*(M==0),atol=1.e-14)
            np.testing.assert_allclose(L@D,-1.*(J+K==1),atol=1.e-14)
            np.testing.assert_allclose(C@D@D,-p*K*(1+p*(K-1))*(M==0),atol=1.e-14)
            for lam in (-.1,0.,.1):
                def shifted(s,d):
                    return full(lam,theta,[(0,d,lambda t:s),(d,15,lambda t:0.),
                               (15,20-d,lambda t:H),(20-d,20,lambda t:H-s)])
                d=.001
                f0,f1,f2=(shifted(s,d) for s in (0,H/2,H))
                assert C@f2 < C@f0 and L@f2 > L@f0
                for c in (C,L):
                    np.testing.assert_allclose((c@(f2-f0))/(H*d),-c@D@f0,rtol=.025,atol=1.e-8)
                # For a convex objective the midpoint could not be above the chord.
                curvature=(C@(f2-2*f1+f0))/(d*H/2)**2
                assert curvature<0
                np.testing.assert_allclose(curvature,C@D@D@f0,rtol=.03,atol=2.e-7)
                count+=1
    cs.U=original
    print('Verified transfer signs, derivative and fixed-budget curvature in',count,'examples.')

def Jvalue(c,lam,parts):
    f=[0.,0.]
    for left,right,h in parts:
        v=solve_ivp(lambda t,y:[1-(c+h(t))*y[0],exp(-lam*(T-t))*y[0]],
                    (left,right),f,method='DOP853',rtol=1.e-12,atol=1.e-14)
        assert v.success
        f=v.y[:,-1]
    return f[1]

def bound_tests():
    count=0
    for lam in (-.1,0.,.1):
        ref=arc(lam)
        for beta in (.2375,1,5,20):
            b=a+beta
            zero=[(0.,T,lambda t:0.)]
            base=Jvalue(b,lam,zero)
            budget_bound=max(1,exp(-lam*T))*B/b**2
            # Check the inequality used in the proof. No claim of finding h*.
            assert 0<base-Jvalue(b,lam,ref)<=budget_bound+1.e-9
            cost=Jvalue(a,lam,ref)-Jvalue(b,lam,ref)
            for s in (0.,5.,10.):
                trial=[(l,r,lambda t,v=v:v) for l,r,v in cs.blocks(pulse(s,10))]
                penalty=base-Jvalue(b,lam,trial)
                assert 0<penalty<=budget_bound+1.e-9
                assert cost-(Jvalue(a,lam,trial)-Jvalue(b,lam,trial))<=budget_bound+1.e-9
                count+=1
    print('Checked normalized cost bound with',count,'trial schedules.')

if __name__=='__main__':
    transfer_tests()
    bound_tests()
    table()
