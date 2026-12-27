"""Independent PDF vector-coordinate comparison; no original numerical arrays used.
Requires NumPy, SciPy, PyMuPDF, and agp_checks.py. Run in figure directory.
The PDF coordinates are quantized to roughly 0.01 pt. We report errors in plot
points (pt), not claim more accuracy than the original PDF allows.
"""
from agp_checks import *
import fitz
from functools import lru_cache

def spectral_data(model,L,h):
    if model=='tfim':
        k=np.arange(1,L)*np.pi/L; r=np.sqrt(1+h*h-2*h*np.cos(k)); w=4*r; p=np.sin(k)**2/(r*r)/L
        return np.r_[0,w,-w],np.r_[1-p.sum(),p/2,p/2]
    if model=='lmg':
        _,_,x,_,z=lmg(L,h); H=z+2*h*x@x; V=x@x; ws=[]; ps=[]
        for k in [0,1]:
            E,U=eigh(H[k::2,k::2]); v=U.T@V[k::2,k::2]@U; ws.extend((E[:,None]-E).ravel()); ps.extend(abs(v).ravel()**2)
        w,p=np.array(ws),np.array(ps); return w,p/p.sum()
    if model=='four':
        H=sum(op(4,{i:X,(i+1)%4:X}) for i in range(4))+h*(op(4,{1:Z})+op(4,{2:Z})); V=op(4,{1:Z})+op(4,{2:Z})
    else:
        H0,V=base(model,L); H=H0+h*V
    w,p,_=spec(H,V,1.); return w,p
@lru_cache(None)
def base(model,L):
    return spin(L,model,0)
def normval(w,p,mu): return np.sum(p*(w/(w*w+mu*mu))**2)
def pathpts(d): return [d['items'][0][1]]+[it[2] for it in d['items'] if it[0]=='l']

def audit(f,model,L,ytick,Ns):
    ds=fitz.open(f)[0].get_drawings(); x0,y0,x1,y1=ds[1]['rect']; xhi=6 if model=='four' else 3; mu=(2*L+1)*2.**(-(2*L+1)) if model=='lmg' else L*2.**(-L)
    ticks=sorted(set(d['rect'].y0 for d in ds if d['type']=='s' and d['color']==(0.,0.,0.) and abs(d['rect'].x0-x0)<.05 and 1<d['rect'].width<10 and d['rect'].height<.01)); yscale=(ticks[-1]-ticks[0])/(len(ticks)-1)/ytick
    convx=lambda x: round((x-x0)*xhi/(x1-x0),3)
    convy=lambda y:(y1-y)/yscale
    cols=[d for d in ds if d['type']=='s' and len(d['items'])>=250 and d['color']!=(0.,0.,0.)]
    if model=='four':
        full=[(d['rect'].tl+d['rect'].br)/2 for d in ds if d['type']=='f' and d['fill'] and d['fill'][2]>.6 and len(d['items'])==4 and d['rect'].width<10]
    elif model=='chaos' and L==8:
        full=pathpts(next(d for d in ds if d['type']=='s' and d['color']==(0.,0.,0.) and len(d['items'])>250))
    else:
        full=[(d['rect'].tl+d['rect'].br)/2 for d in ds if d['type']=='f' and d['fill']==(0.,0.,0.) and len(d['items'])==4 and 5<d['rect'].width<7]
    errs=[]; peak=(0,0); rel=[]
    for pt in full:
        h=convx(pt.x); w,p=spectral_data(model,L,h); a=normval(w,p,mu); y=convy(pt.y); errs.append(abs(a-y)*yscale)
        if a>peak[1]: peak=(h,a)
    print(f,'full points',len(errs),'max pt error',round(max(errs),4),'median pt',round(np.median(errs),4),'peak on sampled grid',peak,flush=True)
    if model=='four':
        errs=[]
        for pt in pathpts(cols[0]):
            h=convx(pt.x); w,p=spectral_data(model,L,h); errs.append(abs(normval(w,p,mu)-convy(pt.y))*yscale)
        print('   four analytical line vs ED',len(errs),'max pt',max(errs),flush=True); return
    assert len(cols)==len(Ns),(f,len(cols),len(Ns))
    errs={N:[] for N in Ns}; rel=[]
    # all truncations at 11 spread-out x nodes, including the peak region.
    for h in [.15,.25,.34,.5,.6,.85,1.,1.15,1.25,2.,2.8]:
        w,p=spectral_data(model,L,h); fulla=normval(w,p,mu); b=lanc(w,p,2*max(Ns)+2)
        for N,d in zip(Ns,cols):
            if len(b)<2*N+1: a=fulla
            else: a=trunc(b,mu,N)
            pt=min(pathpts(d),key=lambda v:abs(convx(v.x)-h)); assert abs(convx(pt.x)-h)<.0011,(h,convx(pt.x))
            errs[N].append(abs(a-convy(pt.y))*yscale)
            if N==max(Ns): rel.append(abs(a-fulla)/fulla)
    print('   trunc max PDF pt errors', {N:round(max(e),3) for N,e in errs.items()},'max sampled norm relerr vs full',round(max(rel),5),flush=True)
if __name__=='__main__':
 for args in [('4bodyAGP.pdf','four',4,.01,[]),('AGPIntIsing06.pdf','tfim',6,.02,list(range(5))),('AGPIntIsing08.pdf','tfim',8,.02,list(range(7))),('AGPIntIsing10.pdf','tfim',10,.025,list(range(9))),('LMG10V2.pdf','lmg',10,5,[0,3,7,11,23,49]),('LMG30V2.pdf','lmg',30,50,[0,3,7,11,23,69,139]),('XXZ06.pdf','xxz',6,.025,[0,3,7,11,15,31]),('XXZ08.pdf','xxz',8,.05,[3,7,11,15,31,49,69,89]),('AGPChaIsing062.pdf','chaos',6,.05,[3,11,15,23,31,39]),('AGPChaIsing082.pdf','chaos',8,.25,[3,11,15,23,31,39,89])]: audit(*args)
