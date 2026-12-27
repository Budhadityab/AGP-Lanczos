"""Check the new curves against monotonicity, finite termination and precision spot checks."""
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]/'data'

def load(stem):
    return np.genfromtxt(D/(stem+'.csv'),delimiter=',',names=True)

for stem in ['AGPIntIsing10','XXZ06','XXZ08','AGPChaIsing062','AGPChaIsing082']:
    a=load(stem); v=np.array([a[c] for c in a.dtype.names[2:]]).T
    assert np.all(np.isfinite(v)) and np.all(v>=0)
    assert np.min(np.diff(v,axis=1))>-1e-10
    assert np.max(v-a['full'][:,None])<1e-10
    err=np.abs(a['full']-a[a.dtype.names[-1]])/a['full']; i=np.argmax(err)
    print(stem,'final order max relative error',err[i],'at',a['x'][i])
    if stem in ('AGPIntIsing10','XXZ06'): assert err[i]<1e-10
    if stem=='AGPChaIsing062': assert err[i]<2e-6
    if stem=='AGPChaIsing082': assert np.isclose(a['N139'][120],0.45883872716578,rtol=1e-8)
    if stem=='XXZ08': assert err[i]<.0071
for L in [10]:
    a=load(f'TFIM_b{L}'); assert len(a)==2*L-1 and a['b'][-1]==0 and np.all(a['b'][:-1]>0)
a=load('XXZ08')
print('XXZ08 N89 maximum grid relative error',np.max(abs(a['N89']-a['full'])/a['full']))
for x,f,q in [(0.15,0.204813762003020277,0.20391603871199094),(2.89,0.00352111300553566952,0.0034962838130547878)]:
    r=a[np.argmin(abs(a['x']-x))]; d1=abs(r['full']-f)/f;d2=abs(r['N139']-q)/q
    print('100-digit cross-check',x,'relative discrepancies',d1,d2)
    assert d1<1e-10 and d2<1e-7
b=load('4bodyAGP'); assert np.max(abs(b['analytic']-b['full']))<1e-12
for name in ['AGPToy1','AGPToy2']:
    a=load(name); assert np.isclose(a['full'][-1],a['asymptote'][-1],rtol=1e-12)
print('All data validation checks passed.')
