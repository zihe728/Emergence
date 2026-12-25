"""Finite checks for manuscript A. Run using Python 3.12."""
from itertools import product
from functools import reduce
import numpy as np
from scipy.linalg import expm, eigvalsh
from scipy.integrate import quad
from scipy.stats import poisson

def near(a,b,tol=2e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=tol)


def paulis(N):
    mask=(1<<N)-1
    hits=0
    for i in range(1<<N):
        edge=(i^(((i<<1)&mask)|(i>>(N-1)))).bit_count()
        for j in range(1<<N):
            slow=(i in (0,mask) and j<2)
            rate=edge/4+(j>>1).bit_count()/2
            assert (rate==0)==slow and (slow or rate>=.5)
            if slow:hits+=1
    assert hits==4
    return 4**N

def sites(N):
    # Count interior sites directly by testing missing neighbors.
    best=[0]*N
    for S in range(1,(1<<N)-1):
        b=S.bit_count()
        k=sum(all(S&(1<<((i+j)%N)) for j in (-1,0,1)) for i in range(N))
        best[b]=max(best[b],k)
        assert k<=max(b-2,0)
    assert best==[max(b-2,0) for b in range(N)]
    return (1<<N)-2

def poischeck(N,b,c):
    # Numerical minimax of the two independent totals for a contiguous block.
    T=N*c/(b-2)
    def law(mu):
        m=(b-2)*T*mu/(4*N)
        l=T*(.25+mu/(2*N))
        return np.outer(poisson.pmf(np.arange(80),m),poisson.pmf(np.arange(1600),l)).ravel()
    p,q=law(1/N),law(1)
    near([p.sum(),q.sum()],[1,1])
    ind=np.argsort(-np.divide(q,p+q,out=np.zeros_like(p),where=p+q>0))
    P=np.cumsum(p[ind])
    Q=np.cumsum(q[ind])
    j=np.searchsorted(P+Q,1)
    alpha=(1-P[j-1]-Q[j-1])/(p[ind[j]]+q[ind[j]])
    err=P[j-1]+alpha*p[ind[j]]
    target=1/(1+np.exp(c/4))
    assert abs(err-target) <= c/(4*N)+np.sqrt(b*T)/(2*np.sqrt(2)*N)+1e-9
    print(f'{N:4} {b:2} {c:.1f} {err:.7f} {target:.7f}')

I=np.eye(2)
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.])
Y=1j*X@Z
kron=lambda L:reduce(np.kron,L)
def ring(N,omega=.73):
    D=2**N
    eye=np.eye(D)
    loc=lambda P,j:kron([P if k==j else I for k in range(N)])
    x=[loc(X,j) for j in range(N)]
    z=[loc(Z,j) for j in range(N)]
    bars=[kron([X]*N),kron([Y]+[X]*(N-1)),z[0]]
    near(bars[0]@bars[1],1j*bars[2])
    # Product encoding and a nearest-neighbor unitary circuit.
    bloch=np.array([.4,.5,-.3])
    rho=kron([(I+sum(t*P for t,P in zip(bloch,[X,Y,Z])))/2]+[(I+X)/2]*(N-1))
    near([np.trace(rho@B) for B in bars],bloch)
    W=eye.copy()
    for j in range(N-1):
        C=((eye+z[j])+(eye-z[j])@x[j+1])/2
        W=C@W
    for p,B in zip((X,Y,Z),bars):
        near(W@loc(p,0)@W.T,B)
    psi=np.zeros(D)
    psi[0]=psi[-1]=1/np.sqrt(2)
    init=np.outer(psi,psi).ravel()
    H=omega*z[0]/2
    states=[]
    t=2*np.log(N)
    for mu in (1/N,1.):
        # Independent full density-matrix evolution in row-major vectorization.
        L=-1j*(np.kron(H,eye)-np.kron(eye,H.T))
        def add(P,h):
            L[:]+=h*(np.kron(P,P.conj())-np.eye(D*D))/2
        for j in range(N):
            add(z[j]@z[(j+1)%N],.25)
            add(x[j],.5 if j else .5/N)
            add(z[j],mu/(2*N))
        slope=np.array([[-mu/2,omega,0],[-omega,-(mu+1/N)/2,0],[0,0,-.5/N]])
        B=np.column_stack([P.ravel() for P in bars])
        near(L.conj().T@B,B@slope)
        near(L@eye.ravel(),0)
        state=(expm(t*L)@init).reshape(D,D)
        near(np.trace(state),1.)
        states.append(state)
    p=(1+np.exp(-(1-1/N)*t/2))/2
    near(states[1],p*states[0]+(1-p)*z[0]@states[0]@z[0])
    print(f'N={N}  GHZ mixture coefficient {p:.7f}, minimax lower bound {p/(1+p):.7f}')


print('Pauli strings',sum(paulis(n) for n in range(3,10)))
print('Proper nonempty site sets',sum(sites(n) for n in range(3,14)))
print('Contiguous risk: N, b, c, numerical, predicted limit')
for N in [16,64,256,1024]:
    for c in [1.,4.,8.]:
        poischeck(N,6,c)
for N in [3,4,5]:ring(N)

# Additional small systems for Theorem 2: compare the two quadratic
# forms for the entire Pauli space of the local model at once.
def support_bound(n,samples):
    D=2**n
    strings=list(product(range(4),repeat=n))
    mats=[I,X,Y,Z]
    basis=np.column_stack([kron([mats[j] for j in s]).ravel()/np.sqrt(D) for s in strings])
    weights=np.array([sum(np.exp(min(i,n-i)) for i,j in enumerate(s) if j) for s in strings])
    def diss(s):
        a=np.array([j in [1,2] for j in s],int)
        b=np.array([j in [2,3] for j in s],int)
        return (.25*np.count_nonzero(a-np.roll(a,1))+.5*b[1:].sum()+b[0]/(2*n)+sum(a)/(2*n*n))
    loss=np.array([diss(s) for s in strings])
    assert np.min(loss[1:]) >= 1/(2*n)
    rng=np.random.default_rng(n)
    for _ in range(samples):
        H=np.zeros((D,D),complex)
        for i in range(n):
            edge=np.zeros_like(H)
            for j,k in product(range(1,4),repeat=2):
                ps=[0]*n
                ps[i]=j
                ps[(i+1)%n]=k
                edge+=rng.normal()*kron([mats[t] for t in ps])
            H+=edge/np.linalg.norm(edge,ord=2)
        K=1j*(np.kron(H,np.eye(D))-np.kron(np.eye(D),H.T))
        L=basis.conj().T@K@basis-np.diag(loss)
        near(L+L.conj().T,-2*np.diag(loss))
        test=weights[:,None]*L+L.conj().T*weights[None,:]-8*(1+np.e)*np.diag(weights)
        assert eigvalsh(test)[-1]<1e-9
    print(f'Weighted support form: {samples} Hamiltonians on {n} sites')
for n in [3,4]:support_bound(n,10)
print('Additional support bounds passed.')

print("Paper A checks passed.")
