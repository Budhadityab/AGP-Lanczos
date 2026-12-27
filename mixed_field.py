"""Recompute mixed-field Ising curves in symmetry blocks (real dihedral basis)."""
from recompute import np, la, lru_cache, spin, values, save, data

@lru_cache(None)
def mixed_blocks(L):
    H,V=spin(L,'chaos',0); H=H.real; V=V.real; D=1<<L
    T=np.zeros((D,D)); R=np.zeros_like(T)
    for i in range(D):
        T[((i<<1)&(D-1))|(i>>(L-1)),i]=1
        R[int(f'{i:0{L}b}'[::-1],2),i]=1
    # T+T.T commutes with reflection. Its distinct eigenvalues label |k|;
    # reflection splits each pair into real invariant subspaces.
    E,U=la.eigh(T+T.T+np.sqrt(2)*R)
    cuts=np.r_[0,np.flatnonzero(np.diff(E)>1e-9)+1,D]
    blocks=[]
    for i,j in zip(cuts[:-1],cuts[1:]):
        B=U[:,i:j]; h=B.T@H@B; v=B.T@V@B
        assert np.linalg.norm(H@B-B@h)<1e-10
        assert np.linalg.norm(V@B-B@v)<1e-10
        blocks.append((h,v))
    return blocks

def mixed_spec(L,h,gap_tol=1e-10,weight_tol=1e-27):
    ws=[]; ps=[]
    for H,V in mixed_blocks(L):
        E,U=la.eigh(H+h*V); F=U.T@V@U; i,j=np.triu_indices(len(E),1)
        ws.extend(E[j]-E[i]); ps.extend(F[i,j]**2)
        ws.append(0.); ps.append(np.sum(F.diagonal()**2)/2)
    w=np.array(ws); p=np.array(ps); order=np.argsort(w); w=w[order]; p=p[order]
    groups=np.cumsum(np.r_[True,np.diff(w)>gap_tol]); mass=np.bincount(groups,weights=p)[1:]; freq=np.bincount(groups,weights=p*w)[1:]/np.maximum(mass,1e-300)
    mask=mass>weight_tol; mass=mass[mask]; freq=freq[mask]; freq[freq<gap_tol]=0
    pos=freq>0
    return np.r_[freq,-freq[pos]],np.r_[mass*np.where(pos,1,2),mass[pos]]/(2*mass.sum())

def odd_values(w,p,mu,ns):
    full=np.sum(p*(w/(w*w+mu*mu))**2)
    positive=w>0; x=w[positive]**2; weight=2*p[positive]*x
    norm=np.sqrt(weight.sum()); nmax=min(max(ns)+1,len(x))
    Q=np.empty((len(x),nmax),order='F'); Q[:,0]=np.sqrt(weight)/norm
    diag=[]; off=[]
    for j in range(nmax):
        q=Q[:,j]; r=x*q-(off[-1]*Q[:,j-1] if j else 0); a=q@r; diag.append(a); r-=a*q
        U=Q[:,:j+1]
        for _ in range(2): r-=U@(U.T@r)
        b=np.linalg.norm(r)
        if b<1e-10 or j+1==nmax: break
        off.append(b); Q[:,j+1]=r/b
    diag=np.array(diag)+mu*mu; off=np.array(off); out=[full]
    for N in ns:
        n=min(N+1,len(diag)); ab=np.zeros((2,n)); ab[0]=diag[:n]; ab[1,:-1]=off[:n-1]; rhs=np.zeros(n);rhs[0]=norm
        sol=la.solveh_banded(ab,rhs,lower=True) if n>1 else rhs/ab[0]; out.append(sol@sol)
    return out

def main():
    for L in (6,8):
        ns=[3,11,15,23,31,39,89,139]; stem=f'AGPChaIsing{L:02d}2'
        grid=np.linspace(0,3,601 if L==8 else 301); mu=L*2.**(-L)
        rows=np.array([[h,*odd_values(*mixed_spec(L,h),mu,ns)] for h in grid])
        assert np.min(np.diff(rows[:,2:],axis=1))>-1e-10
        assert np.max(rows[:,2:]-rows[:,1,None])<1e-10
        err=abs(rows[:,1]-rows[:,-1])/rows[:,1]; i=err.argmax(); j=np.argmax(rows[:,1]); print('L',L,'max err',err[i],'at',grid[i],'peak',grid[j],rows[j,1],rows[j,-1], 'generic K',len(mixed_spec(L,.6)[0]),flush=True)
        for h in [.15,.6,2.89]:
            a=np.array(values(*mixed_spec(L,h,1e-11,1e-25),mu,ns)); b=np.array(odd_values(*mixed_spec(L,h),mu,ns)); assert np.allclose(a,b,rtol=1e-8,atol=1e-11)
        save(stem,['x','full']+[f'N{n}' for n in ns],rows)
if __name__=='__main__':main()
