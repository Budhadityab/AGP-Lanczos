import numpy as np
from scipy.linalg import eigh, solveh_banded
from functools import reduce
from scipy.special import comb
from pathlib import Path
import re
X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1.]); I=np.eye(2)
def p(L,**kw): pass
def op(L, terms):
    return reduce(np.kron,[terms.get(i,I) for i in range(L)])
def spin(L,model,h):
    xs=[op(L,{i:X}) for i in range(L)]; zs=[op(L,{i:Z}) for i in range(L)]
    zz=sum(op(L,{i:Z,(i+1)%L:Z}) for i in range(L if model!='xxz' else L-1))
    if model=='xxz':
        H=sum(op(L,{i:P,i+1:P}) for i in range(L-1) for P in [X,Y])+h*zz; V=zz
    else:
        V=sum(xs); H=zz+h*V+(0 if model=='tfim' else (1+np.sqrt(5))/4)*sum(zs)
    return H,V

def lmg(S,J):
    z=np.diag(np.arange(-S,S+1)/S); jp=np.diag(np.sqrt(S*(S+1)-np.arange(-S,S)*(np.arange(-S,S)+1))/S,-1); x=(jp+jp.T)/2; y=(jp-jp.T)/(2j)
    return x+2*J*z@z,z@z,x,y,z

def spec(H,V,mu):
    E,U=eigh(H.real if np.max(np.abs(H.imag))<1e-13 else H); v=U.conj().T@V@U; w=(E[:,None]-E).ravel(); p=(abs(v)**2).ravel(); p/=p.sum(); return w,p,np.sum(p*(w/(w*w+mu*mu))**2)

def lanc(w,p,n):
    mask=p>1e-25; w=w[mask]; p=p[mask]; p=p/p.sum()
    q=np.sqrt(p); qs=[q]; b=[]; old=np.zeros_like(q)
    for k in range(n):
        r=w*q-(b[-1]*old if b else 0); Q=np.array(qs); r-=Q.T@(Q@r); r-=Q.T@(Q@r); bk=np.linalg.norm(r); b.append(bk)
        if bk<1e-10: break
        old,q=q,r/bk; qs.append(q)
    return np.array(b)
def trunc(b,mu,N):
    if N==0: return b[0]**2/(b[0]**2+(b[1] if len(b)>1 else 0)**2+mu**2)**2
    b=np.pad(b[:2*N+2],(0,max(0,2*N+2-len(b)))); diag=b[::2]**2+b[1::2]**2+mu**2; off=b[1:-1:2]*b[2::2]; ab=np.zeros((2,N+1)); ab[0]=diag; ab[1,:-1]=off; rhs=np.zeros(N+1); rhs[0]=b[0]; return np.sum(solveh_banded(ab,rhs,lower=True)**2)
def count(w,p,wt=1e-13,tol=1e-9):
    a=np.sort(w[(p>wt)&(w>tol)]); return 2*(1+np.sum(np.diff(a)>tol) if len(a) else 0)+int(np.sum(p[abs(w)<tol])>wt)
if __name__=='__main__':
 for model,L,hs,Ns in [('tfim',6,[0,.85,1,2],[0,4]),('tfim',8,[0,.9,1],[0,6]),('tfim',10,[0,.92,1],[0,8]),('xxz',6,[0,.5,1,1.25,2,3],[0,31]),('xxz',8,[0,.5,1,1.15,2,3],[3,89]),('chaos',6,[0,.5,1,2.3],[3,39]),('chaos',8,[0,.5,.6,1,2.3],[3,89])]:
    for h in hs:
        H,V=spin(L,model,h); mu=L*2.**(-L); w,p,a=spec(H,V,mu); k=count(w,p); b=lanc(w,p,min(2*max(Ns)+2,k)); print(model,L,h,'norm',a,'K',k,'trunc',[(N,trunc(b,mu,N)) for N in Ns if 2*N+1<=len(b)],'b',b[:4],flush=True)
 for S in [10,30]:
    for J in [0,.25,.34,.5,1]:
        H,V,*_=lmg(S,J); mu=(2*S+1)*2.**(-(2*S+1)); w,p,a=spec(H,V,mu); b=lanc(w,p, min(280,count(w,p))); print('LMG',S,J,'norm',a,'K',count(w,p),'b',b[:3], 'trunc0',trunc(b,mu,0),flush=True)
 for lam in [0,.5,1,4/3,2,6]:
    H=sum(op(4,{i:X,(i+1)%4:X}) for i in range(4))+lam*(op(4,{1:Z})+op(4,{2:Z})); V=op(4,{1:Z})+op(4,{2:Z}); mu=.25; w,p,a=spec(H,V,mu); d=mu**6+8*(3*lam**2+4)*mu**4+16*(3*lam**2+4)**2*mu**2+64*lam**2*(4*lam**4+13*lam**2+32); c=-np.sqrt(2)/d*np.array([mu**4+4*(5*lam**2+4)*mu**2+32*lam**2*(2*lam**2+5),mu**4+8*(lam**2+2)*mu**2+16*lam**2*(lam**2+6),16*lam*(7*lam**2+mu**2)]); print('four',lam,a,2*c@c,'K',count(w,p),flush=True)
