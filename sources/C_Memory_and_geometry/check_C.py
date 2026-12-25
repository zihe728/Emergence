"""Finite checks for manuscript C. Run using Python 3.12."""
import itertools as it
from fractions import Fraction as F
from math import exp, sqrt, factorial
from collections import deque, defaultdict
import numpy as np
from scipy.linalg import expm, eigh
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh, expm_multiply
from scipy.stats import binom, poisson
rng=np.random.default_rng(931274)

def close(x,y,tol=1e-10):
    assert np.max(np.abs(np.asarray(x)-np.asarray(y)))<tol
def op(a):return np.linalg.norm(a,2)
def hs(a):return np.linalg.norm(a)/sqrt(len(a))
def rand(d):return rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))

def ring(n):return [(i,(i+1)%n) for i in range(n)]
def lattice(l):
    return [(u,v) for u in range(l*l) for v in
            [l*(u//l)+(u+1)%l,(u+l)%(l*l)]]
def heat(n,edges,beta):
    d=2**n;idx=np.arange(d)
    s=1-2*((idx[:,None]>>np.arange(n))&1)
    score=sum(s[:,i]*s[:,j] for i,j in edges)
    p=np.exp(beta*(score-score.max()));p/=p.sum()
    h=np.zeros_like(s)
    for i,j in edges:h[:,i]+=s[:,j];h[:,j]+=s[:,i]
    rates=1/(1+np.exp(2*beta*s*h))
    Q=sp.csr_matrix((rates.ravel(),(np.repeat(idx,n),(idx[:,None]^(1<<np.arange(n))).ravel())),shape=(d,d))
    Q=Q-sp.diags(rates.sum(1))
    return s,p,Q

def ground(p,Q):
    a=np.sqrt(p);H=-sp.diags(a)@Q@sp.diags(1/a)
    assert np.max(np.abs((H-H.T).data),initial=0)<1e-11
    return (H+H.T)*.5
for n in range(3,10):
    s,p,Q=heat(n,ring(n),.68)
    H=ground(p,Q)
    close(eigh(H.toarray(),eigvals_only=True,subset_by_index=[0,1])[1],1-np.tanh(1.36))
print('Cycle heat-bath gap checked, N = 3..9, beta=0.68')
# Small volumes illustrate spectral data only. Tie broken by the first spin.
for l in [3,4]:
    n=l*l
    s,p,Q=heat(n,lattice(l),.55)
    H=ground(p,Q); m=s.sum(1)
    phase=np.where(m==0,s[:,0],np.sign(m)); a=phase*np.sqrt(p)
    close(p@phase,0)
    vals,vec=eigsh(H,k=3,which='SA',tol=1e-11,v0=rng.normal(size=len(p)))
    assert abs(vals[0])<1e-10 and vals[1]>0
    assert vals[1]<=a@(H@a)+1e-10
    close(a@(H@a),2*p@(Q.multiply(phase[:,None]!=phase[None,:]).sum(axis=1).A1))
    print('Square',l,'gap %.7f next %.7f phase energy %.7f squared overlap %.7f'%
          (vals[1],vals[2],a@(H@a),(a@vec[:,1])**2))
def walker_test(n,edges,k):
    s,p,Q=heat(n,edges,.55)
    H=ground(p,Q)
    M=n**(2*k)
    walker=np.zeros((n,n))
    for i,j in edges:
        walker[i,i]+=1;walker[j,j]+=1;walker[i,j]-=1;walker[j,i]-=1
    W=sp.csr_matrix((1,1))
    for _ in range(2*k):W=sp.kronsum(W,sp.csr_matrix(walker))
    common=sp.kron(W,sp.eye(len(p)),format='csr')
    base=common+sp.kron(sp.eye(M),H,format='csr')
    extra=sp.csr_matrix(base.shape)
    configs=np.array(list(it.product(range(n),repeat=2*k)))
    for j in range(n):
        active=np.any(configs[:,:k]==j,axis=1)&np.any(configs[:,k:]==j,axis=1)
        close(active.mean(),(1-(1-1/n)**k)**2)
        idx=np.arange(len(p));dest=idx^(1<<j)
        R=sp.csr_matrix((np.asarray(Q[idx,dest]).ravel(),(idx,dest)),shape=Q.shape)
        R-=sp.diags(R.sum(1).A1)
        extra+=sp.kron(sp.diags(1.*active),ground(p,R),format='csr')
    G=base+extra
    mu=np.tile(p,M)/M
    close(G@np.sqrt(mu),0)
    for _ in range(60):
        u=rng.normal(size=len(mu))
        form=u@(base@u);ff=u@(G@u)
        assert form-1e-9<=ff<=2*form+1e-9
    g=np.sqrt(mu)*np.tile(np.sign(s.sum(1)),M)
    A=g@(base@g)
    close(g@(G@g),A*(1+(1-(1-1/n)**k)**2))
    # Norm bound for a generic function after G-smoothing.
    u=rng.normal(size=len(mu));u/=np.linalg.norm(u)
    f=expm_multiply(-.6*G,u)
    assert f@(base@f)<=1/(2*exp(1)*.6)+1e-12
    print('Walker comparison: sites',n,'per species',k,'joint dimension',G.shape[0])
walker_test(3, ring(3),3)
walker_test(9, lattice(3),1)

# Connected comparison. Independent transfer calculation (periodic in both
# directions). D contains the mean of the signs in one column.
def strip_var(w,l,beta):
    cols=np.array(list(it.product([-1,1],repeat=w)))
    vertical=np.sum(cols*np.roll(cols,1,axis=1),axis=1)
    M=np.exp(beta*(cols@cols.T+(vertical[:,None]+vertical[None,:])/2))
    eig,U=eigh(M); z=eig/eig[-1]
    assert min(z)>0
    D=U.T@np.diag(np.mean(cols,axis=1))@U
    res=0.
    for k in range(l):
        res+=(z**k)@(D**2)@(z**(l-k))
    return res/(l*np.sum(z**l))

def rect(w,l):
    return [(x*w+y,z) for x in range(l) for y in range(w) for z in
            [x*w+(y+1)%w, ((x+1)%l)*w+y]]
for w,l in [(3,3),(3,4),(4,4)]:
    n=w*l
    edges=rect(w,l)
    s,p,Q=heat(n,edges,.55)
    close(p@(s.mean(axis=1)**2),strip_var(w,l,.55))
    if n==9:
        close(eigh(ground(p,Q).toarray(),eigvals_only=True,subset_by_index=[0,1])[1]>=exp(-4*.55*(2*w+2))/(n*(1+exp(8*.55))),1)
    print('Direct vs column transfer variance matched',w,l)
for w in range(3,10):
    for l in [3,4,5,8,13,24]:
        edges=rect(w,l)
        cuts=[sum((i<a)!=(j<a) for i,j in edges) for a in range(w*l)]
        assert max(cuts)<=2*w+2
print('Column cut bounds passed on 42 rectangles.')
# Enumerate all ordered pairs on 3 by 3 and check the recombination used in the path bound.
w=l=3;n=w*l
s,p,Q=heat(n,rect(w,l),.55)
idx=np.arange(1<<n)
pairs=0
for j in range(n):
    low=(1<<j)-1
    a,b=np.nonzero(((idx[:,None]^idx)&(1<<j))!=0)
    z=(a&~low)|(b&low)
    h=(b&~low)|(a&low)
    assert np.all(((z&~low)|(h&low))==a)
    assert np.all(((h&~low)|(z&low))==b)
    cut=sum((u<j)!=(v<j) for u,v in rect(w,l))
    assert np.max(np.log(p[a])+np.log(p[b])-np.log(p[z])-np.log(p[h]))<=4*.55*cut+1e-10
    pairs+=len(a)
print('Path transitions with recombination and weight checks:',pairs)
for l in [16,128,1024,8192]:
    value=strip_var(4,l,.55)
    bound=2*exp(2*.55*4)/l
    assert 0<value<=min(1,bound)
    print('Width 4, length',l,'variance %.8f bound %.8f'%(value,bound))
print('Connected comparison checks passed.')

from itertools import product
from functools import reduce
import numpy as np
from scipy.linalg import expm, eigvalsh
from scipy.integrate import quad
from scipy.stats import poisson

def near(a,b,tol=2e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)


def walkers(a,b,t):
    def lap(k):
        U=np.roll(np.eye(k),1,axis=1)
        return U+U.T-2*np.eye(k)
    Q=np.kron(lap(a),np.eye(b))+np.kron(np.eye(a),lap(b))
    eig=lambda x:4*np.sin(np.pi*np.arange(x)/x)**2
    rates=(eig(a)[:,None]+eig(b)[None,:]).ravel()
    near(expm(t*Q)[0,0],np.exp(-t*rates).mean())
    z=rates[1:]
    v=2*np.sum((z*t+np.expm1(-z*t))/z**2)/(a*b)
    lam,V=np.linalg.eigh(Q)
    ref=2*quad(lambda u:(t-u)*(np.sum(V[0]**2*np.exp(lam*u))-1/(a*b)),0,t)[0]
    near(v,ref)
    print(f'{a}x{b}, U={t:g}, variance {v:.7f}')


for pair in [(4,9),(6,6),(5,20),(10,10)]:
    for U in [.7,4.,50.]:walkers(*pair,U)

print("Paper C checks passed.")
