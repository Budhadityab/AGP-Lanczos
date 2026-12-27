"""Symmetry-resolved arbitrary-precision checks at selected parameter values.
For XXZ, magnetization, reflection and spin inversion are resolved. For the
mixed-field periodic Ising chain, use real dihedral irreducible sectors.
"""
import mpmath as m
from itertools import product

def rev(i,L): return int(f'{i:0{L}b}'[::-1],2)
def shift(i,L): return ((i<<1)&((1<<L)-1))|(i>>(L-1))
def xxz_basis(L):
 D=1<<L
 for nm in range(L//2+1):
  states=[i for i in range(D) if i.bit_count()==nm]; flip=nm==L//2
  for r in [1,-1]:
   for s in ([1,-1] if flip else [1]):
    seen=set(); basis=[]
    for i in states:
     if i in seen:continue
     v={}
     for a in [0,1]:
      for b in ([0,1] if flip else [0]):
       j=rev(i,L) if a else i
       if b:j^=D-1
       v[j]=v.get(j,0)+r**a*s**b
     seen.update(v); n=m.sqrt(sum(x*x for x in v.values()))
     if n: basis.append({j:x/n for j,x in v.items() if x})
    if basis:yield basis,(1 if flip else 2)

def chaos_basis(L):
 D=1<<L; tol=m.power(10,-m.mp.dps+10)
 for k in range(L//2+1):
  nonreal=k not in [0,L//2]; cos=[m.cos(2*m.pi*k*j/L) for j in range(L)]
  for sign in ([1] if nonreal else [1,-1]):
   seen=set(); basis=[]
   for i in range(D):
    if i in seen:continue
    orbit=set(); j=i
    for _ in range(L): orbit.update([j,rev(j,L)]); j=shift(j,L)
    seen.update(orbit); local=[]
    for ii in sorted(orbit):
     v={j:m.mpf(0) for j in orbit}; j=ii
     for c in cos:
      v[j]+=c; v[rev(j,L)]+=sign*c; j=shift(j,L)
     for u in local:
      z=m.fsum(v[j]*x for j,x in u.items())
      for j,x in u.items():v[j]-=z*x
     n=m.sqrt(m.fsum(x*x for x in v.values()))
     if n>tol:local.append({j:x/n for j,x in v.items() if abs(x/n)>tol})
    basis.extend(local)
   if basis:yield basis, (2 if nonreal else 1)

def action(L,model,i,h):
 z=[1-2*((i>>j)&1) for j in range(L)]; V={}; H={}
 if model=='xxz':
  V[i]=sum(z[j]*z[j+1] for j in range(L-1)); H[i]=h*V[i]
  for j in range(L-1):
   if z[j]!=z[j+1]:H[i^(3<<j)]=2
 else:
  H[i]=sum(z[j]*z[(j+1)%L] for j in range(L))+(1+m.sqrt(5))/4*sum(z)
  for j in range(L):V[i^(1<<j)]=1; H[i^(1<<j)]=h
 return H,V

def calc(model,L,h,dps,Ns):
 m.mp.dps=dps; h=m.mpf(h); W=[]; P=[]; size=0; sectors=xxz_basis(L) if model=='xxz' else chaos_basis(L); acts=[action(L,model,i,h) for i in range(1<<L)]
 for basis,mult in sectors:
  D=len(basis); size+=D*mult; H=m.matrix(D); V=m.matrix(D)
  for a,v in enumerate(basis):
   Hv={}; Vv={}
   for i,x in v.items():
    for dest,A in zip([Hv,Vv],acts[i]):
     for j,y in A.items():dest[j]=dest.get(j,0)+x*y
   for b,u in enumerate(basis):
    H[b,a]=m.fsum(x*Hv.get(j,0) for j,x in u.items()); V[b,a]=m.fsum(x*Vv.get(j,0) for j,x in u.items())
  E,U=m.eigsy((H+H.T)/2); F=U.T*V*U
  for a in range(D):
   for b in range(D):
    W.append(E[a]-E[b]); P.append(mult*F[a,b]**2)
 assert size==1<<L,(size,L)
 Psum=m.fsum(P); p=[v/Psum for v in P]; q=[m.sqrt(v) for v in p]; old=[m.mpf(0)]*len(q); bs=[]; mu=m.mpf(L)*m.power(2,-L); full=m.fsum(v*(w/(w*w+mu*mu))**2 for w,v in zip(W,p)); print(model,L,h,dps,'full',m.nstr(full,18), 'support length',len(W),flush=True)
 for n in range(1,2*max(Ns)+3):
  bn=bs[-1] if bs else 0; r=[w*v-bn*u for w,v,u in zip(W,q,old)]; new=m.sqrt(m.fsum(v*v for v in r)); bs.append(new); old,q=q,[v/new for v in r]
  if n%2==0 and n//2-1 in Ns:
   N=n//2-1; diag=[bs[2*i]**2+bs[2*i+1]**2+mu*mu for i in range(N+1)]; off=[bs[2*i+1]*bs[2*i+2] for i in range(N)]; rhs=[bs[0]]+[m.mpf(0)]*N
   for i in range(N):
    f=off[i]/diag[i]; diag[i+1]-=f*off[i]; rhs[i+1]-=f*rhs[i]
   x=[m.mpf(0)]*(N+1); x[N]=rhs[N]/diag[N]
   for i in range(N-1,-1,-1):x[i]=(rhs[i]-off[i]*x[i+1])/diag[i]
   print('N',N,'norm',m.nstr(m.fsum(v*v for v in x),18),flush=True)
if __name__=='__main__':
 for args in [('xxz',6,'.15',100,[31]),('xxz',8,'.15',100,[49,69,89]),('chaos',8,'.34',100,[15,23,31,39,89])]:calc(*args)
