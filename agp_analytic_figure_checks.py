"""Cross-check the three toy plots and the full Lanczos sequence plots.
Uses exact moments for Bessel correlations, finite spectral sum for SU(2),
closed forms for Gaussian/sech, and a Jacobi spectral trace invariant.
"""
from agp_figure_checks import *
import mpmath as m
from math import comb
from fractions import Fraction as F
COLORS=[(0.,.4471,.698),(.8353,.3686,0.),(0.,.6196,.451)]
def markers(ds,c):
 return [((d['rect'].x0+d['rect'].x1)/2,(d['rect'].y0+d['rect'].y1)/2) for d in ds if d['fill'] and all(abs(a-b)<1e-4 for a,b in zip(c,d['fill']))][:-1]
def bessel_b(plus,N):
 # Exact rational Hankel inner products; monic recurrence.
 moments=[F(0) if k%2 else F(4**(k//2)*comb(k,k//2)**2,(k//2+1 if plus else 1)) for k in range(2*N+1)]
 def dot(a,b):return sum(x*y*moments[i+j] for i,x in enumerate(a) for j,y in enumerate(b))
 p=[F(1)]; old=[]; norm=dot(p,p); bs=[]; beta=F(0)
 for n in range(1,N+1):
  q=[F(0)]+p
  for j,x in enumerate(old):q[j]-=beta*x
  nn=dot(q,q); beta=nn/norm; bs.append(np.sqrt(float(beta))); old,p,norm=p,q,nn
 return bs

def toy():
 m.mp.dps=100
 for f,kind in [('AGPToy1.pdf','gauss'),('AGPToy2.pdf','sech')]:
  ds=fitz.open(f)[0].get_drawings(); lines=[d for d in ds if d['type']=='s' and len(d['items'])>750]; sy=(312.48-50.40)/60; xscale=(478.43-88.1)/200
  errs=[]; referrs=[]
  for k,pt in enumerate(pathpts(lines[0])):
   if k%20 and k!=792: continue
   L=m.mpf(round((pt.x-88.1)/xscale*4)/4); mu=L*m.power(2,-L)
   if kind=='gauss': a=(m.sqrt(m.pi/2)*m.exp(mu**2/2)*(mu**2+1)*m.erfc(mu/m.sqrt(2))/mu-1)/2/L
   else:
    eta=5; alpha=4; z=(eta+mu/alpha)/2; Fv=2**eta/(alpha*eta+mu)*m.hyp2f1(eta,z,z+1,-1); Tv=2**eta/(alpha*eta+mu)**2*m.hyper([eta,z,z],[z+1,z+1],-1); a=(Fv/mu-Tv)/2/L
   errs.append(abs(float(m.log10(a))*sy-(312.48-pt.y)))
  for pt in pathpts(lines[1])[::20]:
   L=m.mpf(round((pt.x-88.1)/xscale*4)/4); a=(m.power(2,L) if kind=='gauss' else m.exp(L/m.sqrt(2)))/L; referrs.append(abs(float(m.log10(a))*sy-(312.48-pt.y)))
  print(f,'sampled analytic curve max pt error',max(errs),'reference max pt error',max(referrs))
 ds=fitz.open('AGPToy3SU2.pdf')[0].get_drawings(); sy=(329.95-11.81)/3; sx=(478.53-92.29)/200; errs=[]
 for x,y in markers(ds,COLORS[0]):
  L=round((x-92.29)/sx); mu=m.mpf(L)*m.power(2,-L); a=m.fsum(m.binomial(L,k)*m.power(2,-L)*(L-2*k)**2/(mu**2+(L-2*k)**2)**2 for k in range(L+1))/L; errs.append(abs(float(m.log10(a)+4)*sy-(329.95-y)))
 print('AGPToy3SU2.pdf','all markers',len(errs),'max pt error',max(errs))
 ds=fitz.open('OscillatoryLanczos.pdf')[0].get_drawings(); errs=[]
 for plus,c in zip([True,False],COLORS):
  b=bessel_b(plus,25); ee=[]; shown=[]
  for x,y in markers(ds,c):
   n=round((x-73.56)/15.9472); v=4+(157.99-y)/859.8; ee.append(abs(v-b[n-1])); shown.append(n)
  print('OscillatoryLanczos.pdf','plus J1^2',plus,'omitted n',sorted(set(range(1,26))-set(shown)),'b first 3',b[:3],'max b error',max(ee))

def invariant():
 for S in [10,30]:
  f=f'LMGS{S}Lanczos.pdf'; ds=fitz.open(f)[0].get_drawings(); sy=(323.05-88.56)/1.5
  for c,J in zip(COLORS,[1,.5,.25]):
   b=np.array([(323.05-y)/sy for x,y in markers(ds,c)]); _,_,x,_,z=lmg(S,J); H=z+2*J*x@x; gaps=[]
   for k in [0,1]:
    E=eigh(H[k::2,k::2],eigvals_only=True); gaps.extend((E[:,None]-E)[np.triu_indices(len(E),1)])
   print(f,'J',J,'len',len(b),'first 3',b[:3],'trace relative error',np.sum(b*b)/np.sum(np.array(gaps)**2)-1)
 ds=fitz.open('XXZLanczos08_logn.pdf')[0].get_drawings(); sy=(323.05-41.67)/18
 for d,c in zip([.5,1,2],COLORS):
  b=np.array([(323.05-y)/sy for x,y in markers(ds,c)]); w,p=spectral_data('xxz',8,d); a=np.sort(w[(p>1e-16)&(w>1e-9)]); a=a[np.r_[True,np.diff(a)>1e-9]]; print('XXZLanczos08_logn.pdf','Delta',d,'len',len(b),'K estimate',2*len(a)+1,'first 3',b[:3],'trace relative error',np.sum(b*b)/np.sum(a*a)-1)
 ds=fitz.open('AGPIntIsingLanczos060810.pdf')[0].get_drawings()
 for L,c in zip([6,8,10],COLORS):
  pts=markers(ds,c); data=[(round((x-59.02)/21.458),(315.92-y)/46.787) for x,y in pts]; w,p=spectral_data('tfim',L,1); b=lanc(w,p,2*L-1); err=max(abs(v-b[n-1]) for n,v in data if n<2*L-1); print('AGPIntIsingLanczos060810.pdf','L',L,'max nonterminal b error',err,'terminal/post-terminal points',[(n,v) for n,v in data if n>=2*L-1])
if __name__=='__main__':
 toy(); invariant()
