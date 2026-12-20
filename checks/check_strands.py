"""Independent numerical audit for the strand-segregation v6 draft.
Usage: python check_strands.py /path/to/Strand_Segregation_v6_Overleaf.zip
Requires numpy and scipy. Reads only the Figure 2 schedules and
the Figure 3B data for comparison. It does not optimize the schedules.
"""
from zipfile import ZipFile
from sys import argv
from itertools import product
from math import comb
import csv
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root, brentq

n=4
U, eps, phi=.01,.25,.2
states=[p for p in product(range(n+1), repeat=3) if sum(p)<=n]
idx={s:i for i,s in enumerate(states)}
J,K,M=np.array(states).T
N=len(states)
assert N==35
def operators(theta):
    # Marginal daughter kernel and unit repair operator, columns = source.
    D=np.zeros((N,N))
    A=np.zeros_like(D)
    for i,(j,k,m) in enumerate(states):
        p={(0,0,m):1.}
        for law in ([[(0,0,0,.5),(0,1,0,.5)]]*j+
                    [[(0,1,0,.5),(0,0,1,.5*phi),(0,0,0,.5*(1-phi))]]*k+
                    [[(0,0,0,1-U),(1,0,0,U)]]*(n-j-k-m)):
            r={}
            for (a,b,c),v in p.items():
                for x,y,z,w in law:
                    s=(a+x,b+y,c+z)
                    r[s]=r.get(s,0)+v*w
            p=r
        for s,v in p.items(): D[idx[s],i]=v
        A[i,i]=-j-k
        if j: A[idx[j-1,k,m],i]=j
        if k:
            A[idx[j,k-1,m],i]=k*(1-theta*phi)
            A[idx[j,k-1,m+1],i]=k*theta*phi
    assert np.allclose(D.sum(0),1) and np.allclose(A.sum(0),0)
    return 2*D-np.eye(N),A

def blocks(h):
    a=0.
    for stop,rate in h:
        if stop>a: yield a,stop,rate
        a=stop
    assert abs(a-20)<1e-8

def pulse(s,d):
    return [(s,0),(s+d,2/d),(20,0)]
def schedule(z,key):
    v=np.loadtxt(z.open('data_fig2_'+key+'.dat'),skiprows=1)
    assert np.allclose(v[::2,1],v[1::2,1])
    assert np.allclose(v[1:-1:2,0],v[2::2,0])
    return [(float(t),float(h)) for t,h in v[1::2]]
def run(theta,lam,h):
    dr,A=ops[theta]
    birth=.95**(J+K)*(1-lam/(2*eps))**M
    death=eps*1.05**(J+K)*(1+lam/(2*eps))**M
    f=np.eye(N)[0]
    budget=0.
    for start,end,rate in blocks(h):
        def ode(t,f):
            R=(death@f)/(birth@f)
            return R*(dr@(birth*f))-death*f+rate*(A@f)
        v=solve_ivp(ode,(start,end),f,method='DOP853',atol=1.e-14,rtol=1.e-11)
        assert v.success
        budget+=rate*(end-start)
        f=v.y[:,-1]
    assert np.min(f)>-1.e-10 and abs(sum(f)-1)<1.e-10
    lesions=J+K>0
    mutants=M>0
    return [budget,*[10000*f[mask].sum() for mask in
        (lesions&~mutants,mutants,lesions&mutants,lesions)],10000*((J+K)@f),10000*(M@f)]

def ld(v,linked,u=U,r=.8,g=1.3):
    # Nondimensional n=2 equations. The states are 0,1,2cis,2trans.
    # For independently segregating loci use 0,1,2.
    def balance(x):
        one=x[0]
        two=sum(x[1:])
        zero=1-one-two
        R=(zero+g*one+g*g*two)/(zero+r*one+r*r*two)
        inflow=R*(2*u*u*zero+u*r*one)
        if linked:
            b2=[inflow/2-(g*g+2*v)*x[1],inflow/2-(g*g+2*v+R*r*r)*x[2]]
            single=2*x[2]
        else:
            b2=[inflow-(g*g+2*v+.5*R*r*r)*two]
            single=two
        # At one-lesion division, expected number of one-lesion daughters
        # equals (1-u)+u=1, cancelling the parent loss exactly.
        b1=R*(4*u*(1-u)*zero+r*r*single)-(g+v)*one+2*v*two
        return np.array([b1,*b2])
    sol=root(balance,[.02]+[.0001]*(1+linked),tol=1e-11)
    assert max(abs(balance(sol.x)))<1e-11 and min(sol.x)>0
    y=sol.x
    return (sum(y[1:])-(y[0]/2+sum(y[1:]))**2)/u**2
def lead(v,linked,r=.8,g=1.3):
    A=g*g+2*v
    p=2/(g+v)
    return (1+r*p)*((1/A+1/(A+r*r)) if linked else 2/(A+.5*r*r))-p*p
if __name__=="__main__":
    ops=[operators(t) for t in (0,1)]
    with ZipFile(argv[1]) as z,open('strand_counts.csv','w',newline='') as out:
        w=csv.writer(out)
        w.writerow('theta,lambda_M,schedule,budget,lesion_only,any_mutation,both,any_lesion,lesions,mutations'.split(','))
        for t,(key,lam) in product((0,1),[('driver',-.1),('neutral',0.),('del',.1)]):
            ref=schedule(z,'th%d_%s'%(t,key))
            shift=[(1,.05),(15,0),(19,.4),(20,.35)] if t else [(6,0),(7,.05),(15,0),(19,.4),(20,.35)]
            for name,h in [('shift',shift),('supplied',ref),('terminal',pulse(15,5)),('early',pulse(0,10)),('centered',pulse(5,10)),('late',pulse(10,10)),('constant',pulse(0,20))]:
                y=run(t,lam,h)
                w.writerow([t,lam,name,*['%.8f'%v for v in y]])
                if name in ('supplied','terminal'): print(t,key,name,np.round(y,4))
        errors=[]
        for s,m,l in np.loadtxt(z.open('data_fig3b_trade.dat'),skiprows=1):
            y=run(0,-.1,pulse(s,10))
            errors.extend([abs(m-y[2]),abs(l-y[4])])
        assert max(errors)<1.e-6
        print('Max absolute Figure 3B discrepancy per 10000:',max(errors))
        errors=[]
        for v,u,l,*_ in np.loadtxt(z.open('data_ld_nonlinear.dat'),skiprows=1):
            errors.extend([abs(u-ld(v,False)),abs(l-ld(v,True))])
        assert max(errors)<1.e-6
        print('Max absolute Figure B1A marker discrepancy in scaled LD:',max(errors))
        for linked in (True,False):
            print('Linked' if linked else 'Unlinked','leading and U=.01 zeros:',
                  *(brentq(lambda v:f(v,linked),0,1) for f in (lead,ld)))

        # Independent zero-repair check using one-daughter transition matrices.
        for linked in (0,1):
            u,r,g=U,.8,1.3
            P=np.array([[(1-u)**2,(1-u)/2,.25],[2*u*(1-u),.5,.5],[u*u,u/2,.25]])
            if linked:
                P=np.array([[(1-u)**2,(1-u)/2,.5,0],[2*u*(1-u),.5,0,1],
                            [.5*u*u,u/4,.5,0],[.5*u*u,u/4,0,0]])
            k=np.array([0.,1.,2.]+[2.]*linked)
            def rhs(t,f):
                return (2*P-np.eye(len(f)))@(r**k*f)*((g**k)@f)/((r**k)@f)-g**k*f
            f=solve_ivp(rhs,[0,50],np.eye(len(k))[0],rtol=1.e-12,atol=1.e-15).y[:,-1]
            value=(sum(f[2:])-(f@k)**2/4)/u**2
            assert abs(value-ld(0,linked))<1.e-8
            print('Scaled LD, zero repair, linked =',bool(linked),value)
