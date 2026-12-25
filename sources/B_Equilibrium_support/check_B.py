"""Finite checks for manuscript B. Run using Python 3.12."""
from itertools import product
from functools import reduce
import numpy as np
from scipy.linalg import expm, eigvalsh
from scipy.integrate import quad
from scipy.stats import poisson

def near(a,b,tol=2e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)

# Independent construction with 4 core points and 8 directions per layer.
def cube(L):
    u=np.array(list(product([-1.,1.],repeat=3)))/np.sqrt(3)
    v=u[np.prod(u,axis=1)>0]
    a=.25
    f=.25
    q=4**(1/L)
    b=1-f*q
    d=(q-1)*(1/q-f)
    delta=d/(1-q*a*a)
    alpha=(1+3*a*v@u.T)/4
    near(alpha.sum(axis=0),np.ones(8))
    near(alpha.T@v,a*u)
    Q=np.zeros((4+8*L,)*2)
    Q[:4,4:12]=4*delta*alpha/8
    Q[4:12,:4]=alpha.T
    masses=[.25]*4
    points=[v]
    for k in range(1,L+1):
        masses.extend([delta*f**(k-1)/(8*(b if k==L else 1))]*8)
        points.append(a*q**k*u)
        if k<L:
            j=4+8*(k-1)+np.arange(8)
            Q[j,j+8]=f
            Q[j+8,j]=b if k==L-1 else 1
    Q-=np.diag(Q.sum(axis=1))
    pi=np.array(masses)/sum(masses)
    A=-Q*np.sqrt(pi[:,None]/pi[None,:])
    near(A,A.T)
    x=np.vstack(points)
    near(Q@x,-d*x)
    near(pi@Q,0)
    vals=eigvalsh(A)
    near(vals[:4],[0,d,d,d])
    assert vals[4]>=.5*(1-1/np.sqrt(2))**2-1e-10
    eps=-np.expm1(-2*d)
    gap=-np.expm1(-2*vals[4])
    print(f'{L:4} {pi[:4].sum():.6f} {d:.6f} {vals[4]:.6f} {eps/gap:.6f}')

def cascade(a):
    b=a*a
    m=(1-4*a-4*b)/3
    pi=np.array([m]*3+[a]*4+[b]*4)
    P=np.zeros((11,11))
    P[:3,3:7]=(a-b)/(3*m)
    P[:3,7:]=b/(3*m)
    P[:3,:3]=np.eye(3)*(1-P[0].sum())
    P[3:7,:3]=1/3
    for i,(j,k) in enumerate([(3,4),(5,6),(3,5),(4,6)]):
        P[7+i,[j,k]]=.5
    near(pi@P,pi)
    near(P.sum(axis=1),1)
    assert np.min(P)>=0
    near(P[7]+P[8],P[9]+P[10])
    near(abs(P[7]-P[8]).sum(),2)
    B=P*np.sqrt(pi[:,None]/pi[None,:])
    sv=np.linalg.svd(B,compute_uv=False)
    assert np.linalg.norm(B-np.diag([1.]*3+[0.]*8),2) <= 5*np.sqrt(a)
    print(f'{a:.0e} {sv[2]:.8f} {sv[3]:.8f}')


print('Cube: L, core mass, slow rate, first fast rate, loss ratio')
for L in [8,16,32,64,128]:cube(L)
print('Cascade: middle mass, singular values 3 and 4')
for a in (1e-2,1e-3,1e-4,1e-6):cascade(a)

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
# T is an average of unitary conjugations, generally nonnormal.
trials=0
for d in [2,3,4,5]:
    for trial in range(5):
        v=[np.linalg.qr(rand(d))[0] for _ in range(3)]
        T=sum(c*np.kron(x.T,x.conj().T) for c,x in zip([.5,.3,.2],v))
        w,U=eigh(np.eye(d*d)-T.conj().T@T)
        assert abs(w[0])<1e-12 and w[1]>1e-8
        m=1+trial%(d*d-1)
        P=U[:,:m]@U[:,:m].conj().T
        def action(S,a):return (S@a.ravel(order='F')).reshape((d,d),order='F')
        def loss(a):return sqrt(max(0,hs(a)**2-hs(action(T,a))**2))
        for _ in range(10):
            a,b=rand(d),rand(d)
            assert loss(a@b)<=op(a)*loss(b)+op(b)*loss(a)+1e-9
            a,b=action(P,a),action(P,b)
            bound=sqrt(max(0,w[m-1])/w[m])*(op(a)*hs(b)+op(b)*hs(a))
            assert hs(a@b-action(P,a@b))<=bound+1e-9
            trials+=1
print('Bistochastic channel tests:',trials,'pairs in 20 channels, sizes 2 to 5')
for m in [10,100,1000,10000]:
    a=F(1,m); pi=[1/(2*(1+a)),a/(1+a),1/(2*(1+a))]
    P=[[pi[j]*(1+(1+a)*x*y) for j,y in enumerate([-1,0,1])] for x in [-1,0,1]]
    assert P[0][-1]<0
    err=[sum(row[k] for k in (0,2))-int(i!=1) for i,row in enumerate(P)]
    assert sum(w*x*x for w,x in zip(pi,err))==a/(1+a)**2
    assert max(map(abs,err))==1/(1+a)
    print('Three-state check a =',a,'squared L2 loss',a/(1+a)**2,'sup loss',max(map(abs,err)))

print("Paper B checks passed.")
