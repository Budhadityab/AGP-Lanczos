"""Recompute finite-chain AGP curves; retain archival PDF data for legacy panels."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, scipy.linalg as la, mpmath as mp, fitz
from scipy.integrate import quad
from pathlib import Path
import sys
from functools import lru_cache
root=Path(__file__).resolve().parents[1]; data=root/'data'; original=root/'original_figures'
if not original.exists(): original=Path('/mnt/data')
from agp_checks import spin
from agp_analytic_figure_checks import bessel_b,markers,COLORS
from agp_figure_checks import spectral_data,pathpts
from agp_spin_precision import xxz_basis

def save(name,header,arr):
 np.savetxt(data/(name+'.csv'),np.asarray(arr),delimiter=',',header=','.join(header),comments='',fmt='%.16g')

@lru_cache(None)
def xxz_blocks(L):
 H,V=spin(L,'xxz',0); H=H.real; V=V.real; blocks=[]
 for basis,mult in xxz_basis(L):
  T=np.zeros((2**L,len(basis)))
  for j,v in enumerate(basis):
   for i,x in v.items(): T[i,j]=float(x)
  blocks.append((T.T@H@T,T.T@V@T,mult))
 return blocks

def xxz_spec(L,h):
 ws=[]; ps=[]
 for H,V,mult in xxz_blocks(L):
  E,U=la.eigh(H+h*V); F=U.T@V@U; i,j=np.triu_indices(len(E),1)
  w=E[j]-E[i]; p=mult*F[i,j]**2; ws.extend(w); ps.extend(p)
  ws.append(0.); ps.append(mult*np.sum(F.diagonal()**2)/2)
 w=np.array(ws); p=np.array(ps); order=np.argsort(w); w=w[order]; p=p[order]
 groups=np.cumsum(np.r_[True,np.diff(w)>1e-10]); mass=np.bincount(groups,weights=p)[1:]; freq=np.bincount(groups,weights=p*w)[1:]/np.maximum(mass,1e-300)
 mask=mass>1e-27; mass=mass[mask]; freq=freq[mask]; freq[freq<1e-10]=0
 return np.r_[freq,-freq[freq>0]],np.r_[mass*np.where(freq==0,2,1),mass[freq>0]]/(2*mass.sum())

def lanczos(w,p,nmax):
 mask=p>0; w=w[mask]; p=p[mask]; p=p/p.sum(); q=np.sqrt(p); Q=np.empty((len(q),min(nmax,len(q))+1),order='F'); Q[:,0]=q; b=[]
 for k in range(min(nmax,len(q))):
  r=w*Q[:,k]-(b[-1]*Q[:,k-1] if k else 0); U=Q[:,:k+1]
  for _ in range(2):r-=U@(U.T@r)
  bn=np.linalg.norm(r); b.append(bn)
  if bn<1e-10: b[-1]=0;break
  Q[:,k+1]=r/bn
 return np.array(b)

def values(w,p,mu,Ns):
 full=np.sum(p*(w/(w*w+mu*mu))**2); b=lanczos(w,p,2*max(Ns)+2); vals=[]
 for N in Ns:
  # If the recurrence has terminated, solve the actual finite odd-sector
  # system; do not manufacture additional Krylov vectors or copy the ED value.
  n=min(N,len(b)//2-1)
  if n<0: vals.append(0.0);continue
  bb=b[:2*n+2]; diag=bb[::2]**2+bb[1::2]**2+mu*mu; off=bb[1:-1:2]*bb[2::2]; rhs=np.zeros(n+1); rhs[0]=bb[0]; ab=np.zeros((2,n+1));ab[0]=diag;ab[1,:-1]=off; sol=la.solveh_banded(ab,rhs,lower=True) if n else rhs/diag;vals.append(sol@sol)
 return [full,*vals]

def chains():
 for model,L,Ns,stem in [('tfim',10,list(range(9)),'AGPIntIsing10'),('xxz',6,[0,3,7,15,31,69,89,139],'XXZ06'),('xxz',8,[3,7,15,31,49,69,89,139],'XXZ08')]:
  grid=np.linspace(0,3,301); rows=[]
  for h in grid:
   w,p=xxz_spec(L,h) if model=='xxz' else spectral_data(model,L,h)
   rows.append([h,*values(w,p,L*2.**(-L),Ns)])
  save(stem,['x','full']+[f'N{n}' for n in Ns],rows); a=np.array(rows); err=np.max(abs(a[:,1]-a[:,-1])/a[:,1]); print(stem,'max rel error final order',err,'peak',a[np.argmax(a[:,1]),:2],flush=True)
 for L in [10]:
  w,p=spectral_data('tfim',L,1); b=lanczos(w,p,2*L-1);save('TFIM_b'+str(L),['n','b'],np.c_[np.arange(1,len(b)+1),b])

def legacy_curve(stem,model,L,ytick,Ns):
 ds=fitz.open(original/(stem+'.pdf'))[0].get_drawings(); x0,y0,x1,y1=ds[1]['rect']; ticks=sorted(set(d['rect'].y0 for d in ds if d['type']=='s' and d['color']==(0.,0.,0.) and abs(d['rect'].x0-x0)<.05 and 1<d['rect'].width<10 and d['rect'].height<.01)); scale=(ticks[-1]-ticks[0])/(len(ticks)-1)/ytick
 cols=[d for d in ds if d['type']=='s' and len(d['items'])>=250 and d['color']!=(0.,0.,0.)]; assert len(cols)==len(Ns)
 x=np.linspace(0,3,601 if model=='chaos' and L==8 else 301); mu=(2*L+1)*2.**(-(2*L+1)) if model=='lmg' else L*2.**(-L)
 full=[]
 for h in x:
  w,p=spectral_data(model,L,h); full.append(np.sum(p*(w/(w*w+mu*mu))**2))
 y=[full]
 for d in cols:
  pts=pathpts(d); xx=np.array([(p.x-x0)*3/(x1-x0) for p in pts]); yy=np.array([(y1-p.y)/scale for p in pts]); y.append(np.interp(x,xx,yy))
 save(stem,['x','full']+[f'N{n}' for n in Ns],np.c_[x,*y])

def other():
 for stem,model,L,tick,Ns in [('LMG10V2','lmg',10,5,[0,3,7,11,23,49]),('LMG30V2','lmg',30,50,[0,3,7,11,23,69,139])]: legacy_curve(stem,model,L,tick,Ns)
 for S in [10,30]:
  ds=fitz.open(original/f'LMGS{S}Lanczos.pdf')[0].get_drawings(); sy=(323.05-88.56)/1.5
  for c,J in zip(COLORS,[1,.5,.25]):
   b=np.array([(323.05-y)/sy for x,y in markers(ds,c)]);save(f'LMG_b{S}_{J}', ['n','b'],np.c_[np.arange(1,len(b)+1),b])
 ds=fitz.open(original/'XXZLanczos08_logn.pdf')[0].get_drawings(); sy=(323.05-41.67)/18
 for d,c in zip([.5,1,2],COLORS):
  b=np.array([(323.05-y)/sy for x,y in markers(ds,c)]);save(f'XXZ_b{d}', ['n','b'],np.c_[np.arange(1,len(b)+1),b])
 x=np.linspace(0,6,601); y=[]
 for h in x:
  w,p=spectral_data('four',4,h); mu=.25; den=mu**6+8*(3*h*h+4)*mu**4+16*(3*h*h+4)**2*mu**2+64*h*h*(4*h**4+13*h*h+32); c=-np.sqrt(2)/den*np.array([mu**4+4*(5*h*h+4)*mu**2+32*h*h*(2*h*h+5),mu**4+8*(h*h+2)*mu**2+16*h*h*(h*h+6),16*h*(7*h*h+mu**2)]); y.append([h,np.sum(p*(w/(w*w+mu*mu))**2),2*c@c])
 save('4bodyAGP',['x','full','analytic'],y)
 mp.mp.dps=80
 for stem in ['AGPToy1','AGPToy2']:
  rows=[]
  for ll in range(2,201):
   L=mp.mpf(ll); mu=L*2**(-L)
   if stem=='AGPToy1': a=(mp.sqrt(mp.pi/2)*mp.exp(mu**2/2)*(mu**2+1)*mp.erfc(mu/mp.sqrt(2))/mu-1)/2/L;ref=mp.sqrt(mp.pi/2)/2*2**L/L**2
   else:
    f=lambda t: np.exp(-float(mu)*t)*np.cosh(4*t)**(-5); F=quad(f,0,50,epsabs=1e-13)[0]; T=quad(lambda t:t*f(t),0,50,epsabs=1e-13)[0];a=(F/mu-T)/2/L;ref=3*mp.pi/128*2**L/L**2
   rows.append([ll,float(a),float(ref)])
  save(stem,['x','full','asymptote'],rows)
 rows=[]
 for L in range(2,201,2):
  mu=mp.mpf(L)*2**(-L); a=mp.fsum(mp.binomial(L,k)*mp.power(2,-L)*(L-2*k)**2/(mu**2+(L-2*k)**2)**2 for k in range(L+1))/L;rows.append([L,float(a)])
 save('AGPToy3SU2',['x','full'],rows)
 save('OscillatoryLanczos',['n','plus','plain'],np.c_[np.arange(1,26),bessel_b(True,25),bessel_b(False,25)])
if __name__=='__main__':
 if 'chains' in sys.argv:chains()
 if 'other' in sys.argv:other()
