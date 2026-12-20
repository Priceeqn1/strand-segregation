"""Regenerate Figure B1 and compare the two possible orders of damage and segregation.

Run with Python 3.10+ from any directory. Only the standard library is needed.
The files written to the project root follow the parental eligibility rule in the model
(see the per-daughter factors in the transport equation). The other rule appears
only for auditing the archived v2 markers. No compiled code is executed.
"""
from pathlib import Path
import csv
from math import isclose

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
RHO, GAMMA, U = .8, 1.3, .01
GRID = [0, .1, .2, .3, .35, .4, .5, .7, .9, 1]
HEADER = 'hn cov_u cov_l cov_cis cov_trans'

def analytic(v):
    p = 2 / (GAMMA + v)
    influx = 1 + RHO*p
    a = GAMMA**2 + 2*v
    du = 2*influx/(a + RHO**2/2) - p**2
    dc = 2*influx/a - p**2
    dt = 2*influx/(a+RHO**2) - p**2
    return du, (dc+dt)/2, dc, dt

def daughters(linked, post=False):
    """Rows = parent states. Each row sums to TWO daughters: 0, 1, cis, trans.
    When unlinked the split of doubles is just bookkeeping. Their transitions agree.
    """
    u, q = U, 1-U
    # A daughter that misses an old lesion may acquire one at that same
    # locus only in the alternative (post-segregation eligibility) calculation.
    e = u if post else 0.
    zero = (2*q*q, 4*q*u, u*u, u*u)
    # One daughter inherits the lesion and has one genuinely intact site.
    # Her sister receives new lesions at rates u and e at the two sites.
    one = (q*(1-e), q+u*(1-e)+q*e, (u+u*e)/2, (u+u*e)/2)
    cis = ((1-e)**2, 2*e*(1-e), 1+e*e/2, e*e/2)
    trans = (0., 2*(1-e), e, e)
    if not linked:
        cis = trans = tuple((x+y)/2 for x,y in zip(cis,trans))
    rows = (zero, one, cis, trans)
    assert all(isclose(sum(row),2.) and min(row)>=0 for row in rows)
    return rows

def equilibrium(v, linked, post=False):
    """Dimensionless time, v = nu/epsilon. Fourth-order Runge-Kutta to stationarity."""
    d0, d1, dc, dt = daughters(linked, post)
    r,g = RHO,GAMMA
    def rhs(f):
        a,b,c,t = f
        R = (a+g*b+g*g*(c+t))/(a+r*b+r*r*(c+t))
        f0,f1,fc,ft = R*a,R*r*b,R*r*r*c,R*r*r*t
        z,x,y,w = [f0*d0[i]+f1*d1[i]+fc*dc[i]+ft*dt[i] for i in range(4)]
        return (z-f0-a+v*b, x-f1-g*b-v*b+2*v*(c+t),
                y-fc-(g*g+2*v)*c, w-ft-(g*g+2*v)*t)
    h = .05
    f = (1.,0.,0.,0.)
    def advance(k,scale):
        return tuple(x+scale*y for x,y in zip(f,k))
    for step in range(6000):
        k1=rhs(f)
        if max(map(abs,k1))<2.e-15:
            break
        k2=rhs(advance(k1,h/2))
        k3=rhs(advance(k2,h/2))
        k4=rhs(advance(k3,h))
        f=tuple(x+h*(a+2*b+2*c+d)/6 for x,a,b,c,d in zip(f,k1,k2,k3,k4))
    else:
        raise ArithmeticError("Equilibrium residual too large")
    assert abs(sum(f)-1)<1.e-12 and min(f)>=0
    _,one,cis,trans = f
    p=one/2+cis+trans
    return tuple((x-p*p)/U**2 for x in (cis+trans,2*cis,2*trans))

def finite(v, post=False):
    du=equilibrium(v,False,post)[0]
    return (du,*equilibrium(v,True,post))

def zero(fn):
    lo,hi=0.,1.
    assert fn(lo)<0<fn(hi)
    for _ in range(34):
        mid=(lo+hi)/2
        if fn(mid)<0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2

def save(name,rows):
    lines = [HEADER]+[f'{v:.4f} '+' '.join(f'{x:.6f}' for x in row) for v,row in rows]
    (OUT/name).write_text('\n'.join(lines)+'\n',encoding='ascii')

if __name__ == '__main__':
    save('data_ld_analytic.dat',[(j/100,analytic(j/100)) for j in range(101)])
    rows=[(v,finite(v)) for v in GRID]
    save('data_ld_nonlinear.dat',rows)
    old=(HERE/'v2_markers.txt').read_text().splitlines()[1:]
    assert len(old)==len(rows)
    errors=[]
    with (HERE/'comparison.csv').open('w',newline='') as fout:
        w=csv.writer(fout)
        w.writerow(['nu_over_eps','quantity','v2_marker','daughter_eligibility','parent_eligibility'])
        for line,(v,corrected) in zip(old,rows):
            vv,*arch=map(float,line.split())
            assert vv==v and len(arch)==4
            post=finite(v,True)
            for k,a,b,c in zip(HEADER.split()[1:],arch,post,corrected):
                errors.append(abs(a-b))
                w.writerow([v,k,f'{a:.6f}',f'{b:.9f}',f'{c:.9f}'])
    assert max(errors)<.5e-6
    print('Daughter rule reproduces all',len(errors),'archived entries to six decimals.')
    print('Estimated crossings of scaled LD (linked, unlinked)')
    for name,fn in [('leading',analytic),('parent',finite),('daughter',lambda x:finite(x,True))]:
        print(name,*(f'{zero(lambda v:fn(v)[i]):.7f}' for i in (1,0)))
