"""Fallback renderer for the supplied data (Julia/GR is the preferred renderer)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter, LogLocator
from matplotlib.colors import LinearSegmentedColormap
root=Path(__file__).resolve().parents[1]
D=root/'data'; O=root/'figures'; O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['cmr10','DejaVu Serif'],'mathtext.fontset':'cm','axes.labelsize':16,'xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':14,'lines.linewidth':2,'axes.grid':False,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'pdf.fonttype':42,'axes.formatter.use_mathtext':True,'axes.unicode_minus':False,'legend.frameon':False})
cm=LinearSegmentedColormap.from_list('orders',['#a4cce3','#4a9dbf','#176986','#12345a'])
colors=['#1c6090','#bc5d26','#168570']; markers=['o','s','^']
def read(s): return np.genfromtxt(D/(s+'.csv'),delimiter=',',names=True)
def setup(x,y,title=None):
 f,a=plt.subplots(figsize=(5.6,4.5),layout='constrained'); a.set(xlabel=x,ylabel=y)
 if title:a.set_title(title,fontsize=16,pad=8)
 a.xaxis.set_major_locator(MaxNLocator(6));a.yaxis.set_major_locator(MaxNLocator(5));return f,a
def done(f,s):
 f.savefig(O/(s+'.pdf'),bbox_inches='tight',pad_inches=.04);plt.close(f)
def normplot(s,x,title,tfim=False,terminal=None):
 d=read(s); f,a=setup(x,r'$Q=\|A_\lambda\|^2$',title); ns=[int(c[1:]) for c in d.dtype.names[2:]]
 if terminal is not None: ns=[n for n in ns if n<=terminal]
 ncol=2 if len(ns)>=6 else 1
 for k,n in enumerate(ns):
  a.plot(d['x'],d['N'+str(n)],color=cm(k/max(1,len(ns)-1)),label=rf'$N={n}$',lw=1.9,zorder=2)
 if terminal is None:
  lab=r'$Q_{\rm full}$'
 else: lab=rf'$Q_{{\rm full}}\ (N\geq {terminal})$'
 # Put exact curve last for reliable visual comparison with high-order estimates.
 a.plot(d['x'],d['full'],color='#202020',lw=1.65,ls='--',label=lab,zorder=4)
 if terminal is None and 'N139' in d.dtype.names:
  # Repaint the upper-cutoff curve with a sparse symbol so near-coincident curves remain distinguishable.
  a.plot(d['x'],d['N139'],ls='none',marker='o',mfc='none',mec=cm(1.0),ms=3.1,markevery=16,zorder=5)
 a.set_xlim(float(d['x'][0]),float(d['x'][-1]));a.set_ylim(bottom=0)
 a.legend(loc='upper right',ncol=ncol,handlelength=1.6,columnspacing=.7,labelspacing=.3,handletextpad=.4)
 done(f,s)
normplot('AGPIntIsing10',r'$h$',r'$L=10$')
for L in [6,8]:normplot(f'XXZ{L:02d}',r'$\Delta$',rf'$L={L}$',terminal=104 if L==6 else None)
for S in [10,30]:normplot(f'LMG{S}V2',r'$J$',rf'$S={S}$')
for L in [6,8]:normplot(f'AGPChaIsing{L:02d}2',r'$h_x$',rf'$L={L}$')
# Four-body: independent ED markers over the analytical line.
d=read('4bodyAGP');f,a=setup(r'$\lambda$',r'$Q=\|A_\lambda\|^2$');a.plot(d['x'],d['analytic'],color=colors[0],label=r'Krylov solution');a.plot(d['x'][::12],d['full'][::12],color='#222222',marker='o',mfc='white',ls='none',ms=3.8,label='Direct evaluation');a.set(xlim=(0,6),ylim=(0,None));a.legend(loc='upper right');done(f,'4bodyAGP')
# TFIM: nested nonterminal values overlap; use different marker sizes and hollow rings.
f,a=setup(r'$n$',r'$b_n$');
for k,L in enumerate([10]):
 d=read(f'TFIM_b{L}');a.plot(d['n'],d['b'],ls='none',marker='o',mfc=colors[k],mec=colors[k],mew=1.3,ms=[8,6,3.4][k],label=rf'$L={L}$')
a.set(xlim=(0,20),ylim=(-.2,5.5));a.legend(loc='lower right');done(f,'AGPIntIsingLanczos10')
# Legacy long sequences: plot exact original sequence lengths using reconstructed coordinates.
for S in [10,30]:
 f,a=setup(r'$n$',r'$b_n$',rf'$S={S}$');a.set_xscale('log');a.xaxis.set_major_locator(LogLocator(base=10))
 for k,J in enumerate([.25,.5,1]):
  d=read(f'LMG_b{S}_{J}');a.scatter(d['n'],d['b'],s=6 if S==30 else 13,c=colors[k],marker=markers[k],label=[r'$J=1/4$',r'$J=1/2$',r'$J=1$'][k],linewidths=0,alpha=.85)
 a.set_ylim(bottom=0);a.legend(loc='upper left',markerscale=1.5);done(f,f'LMGS{S}Lanczos')
f,a=setup(r'$n$',r'$b_n$',r'$L=8$');a.set_xscale('log');a.xaxis.set_major_locator(LogLocator(base=10))
for k,J in enumerate([.5,1,2]):
 d=read(f'XXZ_b{J}');a.scatter(d['n'],d['b'],s=7,c=colors[k],marker=markers[k],label=[r'$\Delta=1/2$',r'$\Delta=1$',r'$\Delta=2$'][k],linewidths=0,alpha=.85)
a.set_ylim(bottom=0);a.legend(loc='lower left',markerscale=1.6);done(f,'XXZLanczos08_logn')
# Toy models: show exact curve and its correct leading asymptote; inset resolves small L.
for stem,title in [('AGPToy1',r'$b_n\sim\sqrt{n}$'),('AGPToy2',r'$b_n\sim n$')]:
 d=read(stem);f,a=setup(r'$L$',r'$Q(\mu_L)/L$',title);a.plot(d['x'],d['full'],color=colors[0],label='AGP');a.plot(d['x'],d['asymptote'],color=colors[1],ls='--',lw=1.8,label=r'Leading asymptote');a.set_yscale('log');a.yaxis.set_major_locator(LogLocator(base=10,numticks=5));a.set_xlim(2,200);a.legend(loc='lower right');inset=a.inset_axes([.09,.58,.39,.34]);inset.plot(d['x'][:9],d['full'][:9],c=colors[0],lw=1.5);inset.plot(d['x'][:9],d['asymptote'][:9],c=colors[1],ls='--',lw=1.4);inset.set_yscale('log');inset.tick_params(labelsize=10);inset.set_xlim(2,10);inset.set_xticks([2,6,10]);done(f,stem)
d=read('AGPToy3SU2');f,a=setup(r'$L$',r'$Q_L(\mu_L)/L$',r'$SU(2),\ \alpha=1$');a.plot(d['x'],d['full'],color=colors[0],marker='o',ms=2.7,markevery=3);a.set_yscale('log');a.set_xlim(2,200);a.yaxis.set_major_locator(LogLocator(base=10));done(f,'AGPToy3SU2')
d=read('OscillatoryLanczos');f,a=setup(r'$n$',r'$b_n$');
for col,c,m,lab in [('plus',colors[0],'o',r'$J_0(4t)^2+J_1(4t)^2$'),('plain',colors[1],'s',r'$J_0(4t)^2$')]:a.plot(d['n'],d[col],ls='none',marker=m,c=c,ms=4,label=lab)
a.set(xlim=(0,26),ylim=(2.65,4.6));a.legend(loc='lower left',fontsize=11);ins=a.inset_axes([.48,.10,.49,.46]);
for col,c,m in [('plus',colors[0],'o'),('plain',colors[1],'s')]:ins.plot(d['n'][3:],d[col][3:],ls='none',marker=m,c=c,ms=3)
ins.set(xlim=(3.5,25.5),ylim=(3.84,4.16));ins.tick_params(labelsize=10);ins.set_xticks([5,15,25]);done(f,'OscillatoryLanczos')
print('Rendered',len(list(O.glob('*.pdf'))),'figures')
