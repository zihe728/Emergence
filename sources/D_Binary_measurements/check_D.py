"""Finite checks for manuscript D. Run using Python 3.12."""
import numpy as np
from scipy.optimize import linprog
import sympy as sy
from itertools import combinations, permutations
from fractions import Fraction as F

# Unknowns are two unrestricted 3x3 real branch matrices followed by D.
# We do not impose any symmetrization of the instrument.
def lp_min(vertices, facets, axes, gamma):
    v = np.asarray([(1., *x) for x in vertices])
    def row(b, h, x):
        z = np.zeros(19)
        z[9*b:9*(b+1)] = np.outer(h,x).ravel()
        return z
    u = np.array([1.,0,0])
    obj = np.eye(19)[-1]
    eq, rhs, ub, lim = [], [], [], []
    for x in v:
        eq.append(row(0,u,x)+row(1,u,x))
        rhs.append(1.)
        for h in facets:
            for b in [0,1]:
                ub.append(-row(b,h,x))
                lim.append(0.)
        for a in axes:
            for sign in (-1,1):
                h = np.array(a)*sign
                ub.append(row(0,h,x)+row(1,h,x)-obj)
                lim.append(h@x)
    # Swapping outcome names allows using unordered vertex pairs.
    best = np.inf
    for lo, hi in combinations(v,2):
        diff = row(0,u,hi-lo)
        extra = [row(0,u,x-hi) for x in v]+[row(0,u,lo-x) for x in v]
        ans = linprog(obj, A_ub=ub+extra,b_ub=lim+[0.]*len(extra),
                      A_eq=eq+[diff],b_eq=rhs+[gamma],
                      bounds=[(None,None)]*18+[(0,1)], method="highs")
        if ans.success:
            best = min(best,ans.fun)
        else:
            assert ans.status == 2, ans.message
    return best

tri=[(0,0),(1,0),(0,1)]
Htri=[(1,-1,-1),(0,1,0),(0,0,1)]
# TV of distributions on 3 points equals the largest coordinate discrepancy.
hexagon=[(1,0),(.5,1),(-.5,1),(-1,0),(-.5,-1),(.5,-1)]
Hhex=[(1,0,1),(1,0,-1)]+[(1,i,j/2) for i in [-1,1] for j in [-1,1]]
Ahex=[(0,0,.5),(0,.5,.25),(0,.5,-.25)]
errors=[]
for k in range(21):
    g=k/20
    errors.append(abs(lp_min(tri,Htri,Htri,g)))
    errors.append(abs(lp_min(hexagon,Hhex,Ahex,g)-g/4))
assert max(errors)<1e-8
print("LP: 21 signal levels, 378 vertex-pair problems, max error < 1e-8.")

# Verify the disk identity without sampling a grid.
a,b,g=sy.symbols('a b g', real=True)
for sig in [-1,1]:
    assert sy.expand((1+sig*g*a)**2-(a+sig*g)**2-(1-g*g)*b*b
                     -(1-g*g)*(1-a*a-b*b))==0
print("Disk: both polynomial positivity identities verified exactly.")

# For a polytope, each extremal response Bv=lambda_v v.  Solve this
# without imposing a common eigenvalue or using the direct-sum theorem.
def response_dim(vertices):
    M=sy.Matrix(3,3,sy.symbols("m:9"))
    c=sy.symbols("c:"+str(len(vertices)))
    E=[]
    for z,k in zip(vertices,c):
        v=sy.Matrix([1,*map(F,z)])
        E.extend(M*v-k*v)
    X,_=sy.linear_eq_to_matrix(E, list(M)+list(c))
    return X.cols-X.rank()
dims=[response_dim(x) for x in (tri,hexagon,[(1,0),(0,1),(-1,0),(0,-1)])]
assert dims==[3,1,1]
print("Exact linear response dimensions: triangle 3, hexagon 1, four disk rays 1.")


print("Paper D checks passed.")
