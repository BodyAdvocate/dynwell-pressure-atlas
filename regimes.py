"""Step 1. Local bubble/slug tests, not complete author well models. See step1/README.md."""
import atlas as A
from atlas import g, H, DAY, ATM, flash, friction, choke, law, ramp
from math import pi, exp, sqrt
from pathlib import Path
import argparse, json, platform
import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu, eigs, LinearOperator
from scipy.linalg import eigvals
from scipy.optimize import brentq
from concurrent.futures import ProcessPoolExecutor

OUT=Path('results_step1')
NAMES={5:'I*',6:'H*',8:'I-BS',9:'H-BS',10:'H-exp',11:'H-150',12:'I-low',13:'H-low'}
HOLD={14:'I-fix',15:'H-fix'}
# BS means bubble or Taylor branch only. No automatic claim of slug flow above BS.
@njit(cache=True)
def scales(k,L,R,s,D):
    V=(g*s*(L-R)/L**2)**.25; U=sqrt(g*D*(1-R/L))
    if k in (5,8,12,14):return 1.2-.2*sqrt(R/L),sqrt(2.)*V,.35*U,.30
    return 1.2,(1.5 if k==11 else 1.53)*V,(.345 if k in (9,11) else .35)*U,.25

@njit(cache=True)
def weight(qg,B):
    return 0. if qg<=B else exp(-.1*B/(qg-B))

@njit(cache=True)
def relation(k,a,jg,jl,L,R,s,ml,D,lock=-1):
    c,b,t,p=scales(k,L,R,s,D); i=k in (5,8,12,14)
    B=p*(c*jl+(b*(1-p)**1.75 if i else b))/(1-p*c)
    if k in (5,6):c,v=law(k,a,jg+jl,L,R,s,ml,D,0.)
    elif k in (14,15):
        if lock<0:lock=ramp((a-.50)/.20)
        w=ramp((a-.20)/.10)
        if k==14:v=(1-w)*b*(1-a)**1.75+w*((1-lock)*t+lock*b)
        else:c,v=1.2-.05*lock,(1-w)*b+w*t
    else:
        if k==10:w=weight(jg,B)
        elif k in (12,13):w=ramp((a-.2)/.1)
        else:w=float(lock) if lock>=0 else (1. if jg>B else 0.)
        v=(1-w)*(b*(1-a)**1.75 if i else b)+w*t
    return c,v,B

@njit(cache=True)
def section(k,jg,jl,L,R,s,ml,D):
    lo,hi=0.,1.
    for i in range(54):
        a=.5*(lo+hi);c,v,B=relation(k,a,jg,jl,L,R,s,ml,D)
        if a*(c*(jl+jg)+v)>jg:hi=a
        else:lo=a
    return a,c,v,B

# At fixed total mass flux G, jl = G/L - y*jg. Count physical local roots, not iterations.
def inverse(k,a,G,L,R,s,D):
    c,b,t,p=scales(k,L,R,s,D); y=R/L;h=G/L;top=h/y
    if k!=10:
        roots=[]
        for lock in ((0,1) if k in (8,9,11) else (-1,)):
            C,v,_=relation(k,a,0.,h,L,R,s,.003,D,lock)
            q=a*(C*h+v)/(1-a*C*(1-y))
            if not 0<q<top:continue
            _,_,B=relation(k,a,q,h-y*q,L,R,s,.003,D)
            if lock<0 or (q>B+1.e-14)==bool(lock):roots.append(q)
        return sorted(roots)
    u=p*(c*h+b)/(1-p*c);z=p*c*y/(1-p*c); d=1-a*c*(1-y)
    def F(q):return d*q-a*(c*h+b+(t-b)*weight(q,u-z*q))
    def der(q):
        hq=(1+z)*q-u
        return d if hq<=0 else d-a*(t-b)*weight(q,u-z*q)*.1*u/hq**2
    # d(weight)/dq has at most one maximum on the exponential branch.
    peak=(u+.05*u/(1+z))/(1+z)
    split=[0.,min(peak,top),top]; bounds=[0.,top]
    for l,r in zip(split,split[1:]):
        if der(l)*der(r)<0:bounds.append(brentq(der,l,r,xtol=1e-15))
        if der(l)==0:bounds.append(l)
    bounds=sorted(set(bounds));roots=[x for x in bounds[1:-1] if abs(F(x))<1e-14]
    for l,r in zip(bounds,bounds[1:]):
        if F(l)*F(r)<0:roots.append(brentq(F,l,r,xtol=1e-15))
    return sorted(roots)

@njit(cache=True)
def seed(n,q,k,r,f,D,d):
    Q=q/(DAY*pi*D*D/4);G=(860+140*f+r*A.rg*(1-f))*Q
    x=np.empty(4*n+1);x[::4]=G;p=10.;dx=H/n
    for _ in range(40):
        _,L,R,s,ml,m,rs,b,bg=flash(p,r,303.15,f)
        p=.5*(p+choke(G,(r-rs)*A.rg*(1-f)*Q/G,L,D,d))
    for i in range(n-1,-1,-1):
        T=363.15-60*(i+.5)/n;top=p
        for _ in range(6):
            _,L,R,s,ml,m,rs,b,bg=flash(p,r,T,f)
            jg=(1-f)*(r-rs)*bg*Q;jl=b*Q
            a=section(k,jg,jl,L,R,s,ml,D)[0];rho=(1-a)*L+a*R
            p=top+.5*dx*(rho*g+friction(jl+jg,rho,m,D))/ATM
        x[4*i+1]=p;x[4*i+2]=rs+a*b/((1-f)*(1-a)*bg);x[4*i+3]=jg;p=2*p-top
    return x

@njit(cache=True)
def rhs(x,k,r,f,D,d,lock,pr):
    # Variables: G_in, p, inventory GOR, jg_out, ..., G_out. Zero storage for algebraic jg.
    n=len(x)//4;dx=H/n;area=pi*D**2/4;rho0=860+140*f;feed=rho0+A.rg*r*(1-f)
    rate=x[0]*area*DAY/feed;pw=pr-rate;prev=x[0]*rho0/feed
    M=x.copy();F=np.empty_like(x);lp=lr=lj=lm=0.;minv=margin=1e6;err=amax=0.
    flags=np.empty(n,np.int8)
    for i in range(n):
        h=4*i;p=x[h+1];z=x[h+2];jg=x[h+3];G=x[h+4];T=363.15-60*(i+.5)/n
        a,L,R,s,ml,m,rs,b,bg=flash(p,z,T,f);rho=(1-a)*L+a*R
        fg=jg*R;fl=G-fg;jl=fl/L;j=jl+jg;c,v,B=relation(k,a,jg,jl,L,R,s,ml,D,lock[i])
        flags[i]=1 if jg>B else 0
        if k in (8,9,11):margin=min(margin,abs(jg-B) if lock[i]<0 or lock[i]==flags[i] else -abs(jg-B))
        vg=c*j+v;minv=min(minv,jl/(1-a),vg);amax=max(amax,a)
        fc=fl*rho0/(rho0+A.rg*rs*(1-f))
        M[h+1]=rho0/(b+(1-f)*(z-rs)*bg);M[h+2]=M[h+1]*A.rg*z*(1-f)/rho0;M[h+3]=0.
        F[h+1]=(prev-fc)/dx;F[h+2]=(x[h]-G)/dx-F[h+1];F[h+3]=jg-a*vg
        err=max(err,abs(F[h+3]))
        if i==0:
            # The bottom cell is always on the small-bubble side in this experiment.
            j0=(x[0]+(L-R)*a*v)/(L-(L-R)*a*c)
            F[0]=2*(pw-p)*ATM/dx-rho*g-friction(j0,rho,m,D)+(G-x[0])/dx
        else:
            rm=.5*(rho+lr)
            F[h]=(lp-p)*ATM/dx-rm*g-friction(lj,rm,lm,D)+.5*(x[h-4]-2*x[h]+G)/dx
        prev,lp,lr,lj,lm=fc,p,rho,j,m
    eps=1.e-5*(G+.001);a1=fg+sqrt(fg*fg+eps*eps);a2=fl+sqrt(fl*fl+eps*eps)
    ph=choke(G,a1/(a1+a2),L,D,d)
    F[-1]=2*(p-ph)*ATM/dx-rho*g-friction(j,rho,m,D)+(x[-5]-G)/dx
    return M,F,np.array([pw,ph,rate,fc*area*DAY/rho0,minv,err,amax,margin]),flags


def jac(x,args,eps=2e-7,check=False):
    n=len(x);h=eps*np.maximum(1.,abs(x));off=np.arange(-6,7)[:,None];ij=off+np.arange(n)
    use=(ij>=0)&(ij<n);blocks=np.empty((2,13,n))
    for b in range(13):
        j=np.arange(b,n,13);u=x.copy();v=x.copy();u[j]+=h[j];v[j]-=h[j]
        a=rhs(u,*args);z=rhs(v,*args);idx=np.clip(off+j,0,n-1)
        if check and min(a[2][7],z[2][7])<=0:raise ArithmeticError('FD crosses BS')
        for i in range(2):blocks[i][:,j]=(a[i]-z[i])[idx]/(2*h[j])
    return [csc_matrix((v[use],(ij[use],np.broadcast_to(np.arange(n),ij.shape)[use])),shape=(n,n)) for v in blocks]


def upper(x,a):
    n=len(x)//4
    return np.array([ramp((flash(x[4*i+1],x[4*i+2],363.15-60*(i+.5)/n,a[2])[0]-.50)/.20) for i in range(n)])


def steady(k,n,q,tag='water20'):
    if k in HOLD:
        if q!=22. or tag!='water20':raise ValueError('fixed weights only at reference')
        x,a,o,e=steady(k-9,n,q,tag);u=upper(x,a)
        frozen=(k,*a[1:-2],u,a[-1]);M,F,u0,_=rhs(x,*a);Mh,Fh,uh,_=rhs(x,*frozen)
        assert np.max(abs(F-Fh))<1e-10 and np.array_equal(M,Mh)
        return x,frozen,uh,e
    pars=A.inputs(tag,k);x=seed(n,float(q),*pars);a=(*pars,np.full(n,-1,np.int8),200.)
    scale=np.full(len(x),H/n/x[0]);scale[::4]=1/9810;scale[3::4]=1.
    for _ in range(20):
        M,F,o,flags=rhs(x,*a)
        if np.max(abs((F*scale)[1:]))<3e-10:break
        B=jac(x,(*pars,flags,200.))[1];x[1:]-=splu(B[1:,1:]).solve(F[1:])
    else:raise ArithmeticError('no consistent branch')
    a=(*pars,flags,200.-F[0]*H/(2*n*ATM));M,F,o,mask=rhs(x,*a);err=max(abs(F*scale))
    if not (min(x)>0 and o[4]>0 and o[5]<1e-8 and o[6]<1 and err<1e-8 and abs(o[3]-q)<1e-6 and o[1]<149.99 and not mask[0] and np.array_equal(flags,mask)):raise ArithmeticError('balance')
    return x,a,o,err


def mode(x,a,full=True,eps=2e-7):
    # Schur complement: local algebraic gas flux on the current branch only.
    L,B=jac(x,a,eps,True);gidx=np.arange(3,len(x),4);s=np.flatnonzero(np.arange(len(x))%4!=3)
    D=B[gidx,:][:,gidx];d=D.diagonal()
    if np.min(d)<1.e-6:raise ArithmeticError('non-positive local derivative')
    M=L[s,:][:,s];J=(B[s,:][:,s]-B[s,:][:,gidx]@diags(1/d)@B[gidx,:][:,s]).tocsc()
    if full:w=eigvals(splu(M).solve(J.toarray()))
    else:
        lu=splu(J);op=LinearOperator(J.shape,matvec=lambda v:lu.solve(M@v),dtype=float)
        w=1/eigs(op,k=32,which='LM',v0=1.05+np.cos(np.arange(len(s))*.3782),tol=1e-10,return_eigenvectors=False)
    return 3600*w[np.argmax(w.real)]


def profile(x,a):
    k,r,f,D,d,mask,pr=a;n=len(mask);rows=[]
    for i in range(n):
        p,z,jg,G=x[4*i+1:4*i+5];T=363.15-60*(i+.5)/n
        u,L,R,s,ml,m,rs,b,bg=flash(p,z,T,f);jl=(G-R*jg)/L;j=jl+jg;y=R/L
        al,C,v,B=section(k,jg,jl,L,R,s,ml,D);c,vb,vt,ac=scales(k,L,R,s,D)
        roots=inverse(k,u,G,L,R,s,D);er=min(abs(q-jg) for q in roots)
        rho=L-(L-R)*u;V=(g*s*(L-R)/L**2)**.25;U=sqrt(g*D*(1-y))
        # Mishima-Ishii slug/churn cross-check. NOT the author's entire regime map.
        ci=1.2-.2*sqrt(y);sc=1-.813*(((ci-1)*j+.35*U)/(j+.75*U*(U*D*L/ml)**(1/9)))**.75
        dF=1-u*C*(1-y)
        if k==10 and jg>B:dF-=u*(vt-vb)*weight(jg,B)*.1*(B+(3/7)*y*jg)/(jg-B)**2
        rows.append(dict(law=NAMES[k],N=n,depth=H*(1-(i+.5)/n),pressure=p,T_K=T,inventory=z,G=G,L=L,R=R,y=y,s=s,ml=ml,
            jg=jg,jl=jl,alpha=u,C0=C,vd=v,vg=C*j+v,vl=jl/(1-u),gravity=rho*g,friction=friction(j,rho,m,D),
            jg_crit=B,over_bs=int(jg>B),gap=int(jg>B and jg<ac*(c*j+vt)),sc_margin=sc-jg/(ci*j+.35*U),
            ann_ratio=jg/(3.1*V/sqrt(y)),extrapolate=int(y>.16),dF=dF,roots=len(roots),inv_error=er,section_error=abs(al-u),
            **{f'jg_{l+1}':q for l,q in enumerate(roots)}))
    return pd.DataFrame(rows)


def local():
    # SPE 121351, worked example: rounded velocities in ft/s, NOT inputs for water20.
    jg,j,vb,vt=2.218,4.672,.6952,1.765
    B=(.3*(j-jg)+.25*vb)/.7;v=vb+weight(jg,B)*(vt-vb);alpha=jg/(1.2*j+v)
    assert abs(B-1.3)<1e-10 and abs(v-1.6235)<.0003 and abs(alpha-.3067)<.0001
    L,R,s,ml,D,jl=800.,40.,.025,.003,.062,.09;rows=[]
    for k in NAMES:
        c,b,t,p=scales(k,L,R,s,D);i=k in (5,8,12,14)
        B=p*(c*jl+(b*(1-p)**1.75 if i else b))/(1-c*p)
        for ratio in np.unique(np.r_[np.linspace(.65,1.55,451),.999999,1.,1.000001]):
            q=B*ratio;j=q+jl;a,C,w,z=section(k,q,jl,L,R,s,ml,D)
            roots=inverse(k,a,L*jl+R*q,L,R,s,D);rho=L-(L-R)*a
            assert min(abs(q-r0) for r0 in roots)<1e-9 and abs(q-a*(C*j+w))<1e-12
            if k in (8,9,10,11):
                if ratio==.999999:assert abs(a-p)<1e-5
                if ratio==1.000001:assert abs(a-(p if k==10 else B/(c*(B+jl)+t)))<1e-5
            rows.append(dict(law=NAMES[k],ratio=ratio,jg=q,jl=jl,jg_crit=z,C0=C,vd=w,alpha=a,vg=C*j+w,vl=jl/(1-a),
                grad=rho*g+friction(j,rho,(1-a)*ml+a*1.5e-5,D),roots=len(roots)))
    df=pd.DataFrame(rows);df.to_csv(OUT/'sections.csv',index=False)
    # Three separate manufactured checks: BS of I, BS of H, gas flux with two answers.
    assert abs(np.sqrt(2)*.7**1.75-.76)<.004 and abs(3/7-.429)<.0005 and abs(.25/.7-.357)<.0005
    assert df[df.law=='I-BS'].roots.max()==2 and df[df.law=='H-exp'].roots.max()==3
    demo=dict(SPE121351_jcrit_ft_s=(.3*(4.672-2.218)+.25*vb)/.7,SPE121351_v_ft_s=v,SPE121351_alpha=alpha,tests=len(df))
    (OUT/'local.json').write_text(json.dumps(demo,indent=2));print(demo)


def core(job):
    k,n=job;x,a,o,e=steady(k,n,22.);t=profile(x,a);t.to_csv(OUT/f'profile_{k}_{n}.csv',index=False)
    assert max(t.inv_error.max(),t.section_error.max())<1e-8
    row=dict(k=k,law=NAMES[k],N=n,q=22.,pwf=o[0],pwh=o[1],pres=a[-1],residual=e,gap=t.gap.sum(),multiple=(t.roots>1).sum(),
        neg_deriv=(t.dF<0).sum(),min_dF=t.dF.min(),max_roots=t.roots.max(),max_y=t.y.max(),above016=t.extrapolate.sum(),
        sc_margin=t.sc_margin.min(),max_ann=t.ann_ratio.max(),bs_face=H*t.over_bs.mean(),min_dist=min(abs(t.jg-t.jg_crit)),alpha_max=o[6],
        inv_error=t.inv_error.max(),section_error=t.section_error.max(),full=k!=10 and n<=800)
    if k!=10:
        w=mode(x,a,n<=800);s=mode(x,a,False,1e-7)
        row.update(sigma=w.real,omega=abs(w.imag),period=120*pi/abs(w.imag) if abs(w.imag)>1.e-6 else np.nan,sigma_fd=s.real)
        if k in (5,6):
            v,b,op,ep=A.steady('water20',k,n,22.);w0=A.mode(v,b)
            row.update(dpwf=o[0]-op[0],dstate=max(abs(x[np.arange(len(x))%4!=3]-v)),dsigma=w.real-w0.real)
    print('core',k,n,o[0],row['multiple'],row.get('sigma'),flush=True)
    return row


def sweep(job):
    k,n=job;rows=[]
    for q in np.linspace(18.,26.,65):
        row=dict(k=k,law=NAMES[k],N=n,q=q,issue='')
        try:
            x,a,o,e=steady(k,n,q);row.update(pwf=o[0],pres=a[-1],residual=e,over_bs=sum(map(int,a[-2])))
        except ArithmeticError as exc:row.update(issue=str(exc))
        rows.append(row)
    print('VLP',k,n,'gaps',sum(bool(r['issue']) for r in rows),flush=True)
    return rows


def pulse(job):
    k,n,dt=job;assert k in (5,6,8,9,12,13,14,15)
    x,a,o,_=steady(k,n,22.);y=x.copy();pr=a[-1];area=pi*a[3]**2/4;rho0=860+140*a[2]
    M,F,u,flags=rhs(y,*a);scale=np.maximum(1.,abs(M))*2e-11;scale[::4]*=1.5e4
    def store(m):return m[:-1].reshape(-1,4)[:,1:3].sum(axis=0)*(area*H/n)
    key=f'pulse_{k}_{n}_{dt}';inv=store(M);budget=0.;acc=prev=np.zeros(2);old=M;yp=y;lu=None;data=[];dp=0.;reason='72h'
    minv=u[4];flux=u[5];margin=u[7];trial=np.nan
    for t in range(0,72*3600+1,dt):
        data.append([t/3600,*u[:4],u[0]-o[0],dp,u[7] if k in (8,9) else np.nan])
        if t==72*3600:break
        dp=.01*np.sin(pi*(t+dt)/600.)**2 if t+dt<600 else 0.
        pars=(*a[:-1],pr+dp);base=(4*M-old)/3 if t else M;h=dt*2/3 if t else dt
        z=2*y-yp;err=norm=np.inf
        for it in range(40):
            if np.min(z)<=0 or not np.isfinite(z).all():break
            b,F,obs,flags=rhs(z,*pars);res=b-base-h*F;norm=np.max(abs(res)/scale)
            if norm<1:break
            if lu is None or norm>.35*err or it in (8,16,25):
                L,B=jac(z,pars);lu=splu(L-h*B)
            z-=lu.solve(res);err=norm
        if not (np.min(z)>0 and np.isfinite(z).all() and norm<1):reason='newton';break
        if min(obs[2:5])<=0 or obs[5]>1e-8 or obs[6]>=1 or obs[1]>=149.99:reason='outside';break
        if k in (8,9) and not np.array_equal(flags,a[-2]):reason='BS';trial=(t+dt)/3600;break
        if not t:lu=None
        liquid=(obs[2]-obs[3])*rho0/DAY
        net=np.array([liquid,area*(z[0]-z[-1])-liquid]);prev,acc=acc,((4*acc-prev)/3 if t else acc)+h*net
        budget=max(budget,max(abs(store(b)-inv-acc)/inv));minv=min(minv,obs[4]);flux=max(flux,obs[5]);margin=min(margin,obs[7])
        old,M,yp,y,u=M,b,y,z,obs
    df=pd.DataFrame(data,columns=['hour','pwf','pwh','qin','qout','delta_p','pulse','margin']);end=df.hour.iloc[-1]
    df.to_csv(OUT/(key+'.csv'),index=False,float_format='%.13g')
    row=dict(key=key,k=k,law=(NAMES|HOLD)[k],N=n,dt=dt,pwf0=o[0],pres=pr,end=end,reason=reason,trial=trial,budget=budget,minv=minv,flux=flux,
        margin=margin if k in (8,9) else np.nan,early=np.ptp(df.delta_p[df.hour.between(1,7)]) if end>=7 else np.nan,
        tail=np.ptp(df.delta_p[df.hour>=66]) if end==72 else np.nan,max_abs=df.delta_p.abs().max())
    print('pulse',key,reason,end,row['tail'],budget,flush=True);return row


def time_jobs():
    return [(k,n,20) for n in (200,400,800) for k in (5,6,8,9,12,13,14,15)]+[(k,800,10) for k in (5,8,9,12,14)]+[(k,1600,20) for k in (5,14)]


def contrast(job):
    k,n=job;x,a,o,e=steady(k,n,22.);full=n<=800 or (k in (5,14) and n==1600)
    w=mode(x,a,full);s=mode(x,a,False,1e-7);u=upper(x,a)
    row=dict(k=k,law=(NAMES|HOLD)[k],N=n,full=full,pwf=o[0],pwh=o[1],pres=a[-1],active=np.count_nonzero(u),
        length=H*np.count_nonzero(u)/n,umax=max(u),sigma=w.real,period=120*pi/abs(w.imag),sigma_fd=s.real)
    print('contrast',k,n,row['sigma'],row['period'],flush=True);return row


def contrasts():return [(k,n) for n in (200,400,800,1600,3200) for k in (5,14,6,15)]


def layers(n):
    x,a,o,e=steady(14,n,22.);rows=[];u=a[-2];nmax=int(np.count_nonzero(u));M,F=rhs(x,*a)[:2]
    for count in range(nmax+1):
        mask=u.copy();mask[:n-count]=-1
        b=(*a[:-2],mask,a[-1]);m,f=rhs(x,*b)[:2]
        assert np.array_equal(M,m) and max(abs(f-F))<1e-10
        w=mode(x,b,False)
        rows.append(dict(N=n,top_cells=count,thickness=count*H/n,sigma32=w.real,period=120*pi/abs(w.imag)))
    return rows


def neighbor(k,n,q,m):
 pars=A.inputs('water20',k);x=seed(n,float(q),*pars);mask=(np.arange(n)>=n-m).astype(np.int8);a=(*pars,mask,200.)
 scale=np.full(len(x),H/n/x[0]);scale[::4]=1/9810;scale[3::4]=1.
 for _ in range(20):
    M,F,o,flags=rhs(x,*a)
    if np.max(abs((F*scale)[1:]))<3e-10:break
    B=jac(x,a)[1];x[1:]-=splu(B[1:,1:]).solve(F[1:])
 else:raise ArithmeticError('fixed branch Newton')
 return dict(k=k,N=n,q=q,locked=m,recovered=sum(map(int,flags)),wrong=np.count_nonzero(flags!=mask),min_dist=o[7],res=max(abs((F*scale)[1:])),pwf=200.-F[0]*H/(2*n*ATM)-q)


def inspect_edges():
 data=[]
 for row in pd.read_csv(OUT/'vlp.csv').dropna(subset='issue').itertuples():
    k,n,q=row.k,row.N,row.q;x=seed(n,q,*A.inputs('water20',k));m=sum(map(int,rhs(x,*A.inputs('water20',k),np.full(n,-1,np.int8),200.)[-1]));rows=[neighbor(k,n,q,m+j) for j in range(-2,3)];data+=rows
 pd.DataFrame(data).to_csv(OUT/'edge_trials.csv',index=False)


def audit():
    from scipy.signal import find_peaks
    grid,vlp,c,t,l,edges=[pd.read_csv(OUT/(z+'.csv')) for z in ('grid','vlp','contrast','time','layers','edge_trials')]
    assert len(grid)==24 and len(vlp)==1040 and len(c)==20 and len(t)==len(time_jobs()) and len(l)==196
    assert len(t.drop_duplicates(['k','N','dt']))==len(t) and set(map(tuple,t[['k','N','dt']].values))==set(time_jobs())
    assert not vlp.duplicated(['k','N','q']).any() and not c.duplicated(['k','N']).any()
    missing=vlp[vlp.issue.notna()];assert set(missing.k)<=set([8,9,11]) and len(edges)==5*len(missing)
    assert (edges.wrong>0).all() and (vlp.pwf.isna()==vlp.issue.notna()).all()
    assert grid.inv_error.max()<1e-8 and grid.section_error.max()<1e-8 and grid.dstate.abs().max()<1e-7
    assert grid.dsigma.abs().max()<1e-4 and not grid[grid.k==10].sigma.notna().any()
    assert grid[grid.k==10].multiple.tolist()==[4,8,16] and (grid[grid.k==10].max_roots==3).all()
    assert grid[grid.k==8].sc_margin.min()>.20 and (grid[grid.k.isin([5,6])].multiple==0).all()
    assert (c.sigma-c.sigma_fd).abs().max()<1e-4 and (c.sigma>0).equals((c.k==5)&(c.N>=800))
    for k in [5,6]:
        cols=['N','pwf','pwh','pres','active','umax']
        assert np.allclose(c[c.k==k][cols],c[c.k==k+9][cols],rtol=0,atol=1e-9)
    assert (t.reason=='72h').all() and (t.end==72).all() and t.minv.min()>0 and t.budget.max()<1e-7
    assert t[t.k.isin([8,9])].margin.min()>0 and t.flux.max()<1e-8
    fit=[]
    for r in t.itertuples():
        z=pd.read_csv(OUT/(r.key+'.csv'));h=z.hour.values;p=z.delta_p.values
        assert len(z)==1+72*3600//r.dt and abs(np.ptp(p[h>=66])-r.tail)<1e-10
        assert abs(z.pulse.max()-.01)<1e-10 and not z.pulse[h>=1/6+1e-8].any()
        if r.k not in (5,14) or r.N<800:continue
        idx=find_peaks(p,distance=round(2880/r.dt))[0];idx=idx[(h[idx]>=12)&(h[idx]<=65)&(p[idx]>1.e-7)]
        ref=c[(c.k==r.k)&(c.N==r.N)].iloc[0];slope=np.polyfit(h[idx],np.log(p[idx]),1)[0]
        assert len(idx)>=40 and abs(slope-ref.sigma)<.0003
        fit.append(dict(k=r.k,N=r.N,dt=r.dt,peaks=len(idx),sigma=ref.sigma,fit=slope,period_min=60*np.diff(h[idx]).mean()))
    pd.DataFrame(fit).to_csv(OUT/'fits.csv',index=False)
    # Independent sign isolation on a dense velocity grid at the 200-cell reference section.
    z=pd.read_csv(OUT/'profile_10_200.csv');w=z.iloc[152];gas=np.linspace(.105,.13,25001)
    jl=(w.G-w.R*gas)/w.L;vb=1.53*(g*w.s*(w.L-w.R)/w.L**2)**.25;vt=.35*sqrt(g*.062*(1-w.R/w.L))
    B=(.3*jl+.25*vb)/.7;wt=np.exp(-.1*B/np.maximum(1e-12,gas-B));v=vb+(vt-vb)*wt
    R=gas-w.alpha*(1.2*(gas+jl)+v);idx=np.flatnonzero(R[1:]*R[:-1]<0)
    assert len(idx)==3 and max(abs(gas[idx]-[w.jg_1,w.jg_2,w.jg_3]))<1.1e-6
    pd.DataFrame(dict(jg=gas,jl=jl,alpha=gas/(1.2*(gas+jl)+v),residual=R)).to_csv(OUT/'inverse.csv',index=False)
    import scipy,numba,matplotlib
    info=dict(python=platform.python_version(),unfpy=A.unfpy.__version__,numpy=np.__version__,pandas=pd.__version__,
        scipy=scipy.__version__,numba=numba.__version__,matplotlib=matplotlib.__version__,local=json.loads((OUT/'local.json').read_text()),
        vlp_ok=len(vlp)-len(missing),vlp_failed=len(missing),branch_trials=len(edges),hours72=len(t),max_budget=t.budget.max(),
        max_closure=t.flux.max(),max_inv=grid.inv_error.max(),max_alpha=grid.section_error.max(),max_dsigma=grid.dsigma.abs().max(),
        max_fd=(c.sigma-c.sigma_fd).abs().max(),top_mask_tests=len(l),roots_593m=[w.jg_1,w.jg_2,w.jg_3])
    txt=json.dumps(info,indent=2);(OUT/'audit.json').write_text(txt);print(txt)


def calculate(jobs):
    local()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        def save(fn,work,file,flat=False):
            rows=list(pool.map(fn,work));pd.DataFrame(sum(rows,[]) if flat else rows).to_csv(OUT/(file+'.csv'),index=False)
        save(core,[(k,n) for n in (200,400,800) for k in NAMES],'grid')
        save(sweep,[(k,n) for n in (200,800) for k in NAMES],'vlp',True)
        inspect_edges()
        save(contrast,contrasts(),'contrast')
        save(layers,[400,800,1600,3200],'layers',True)
        save(pulse,time_jobs(),'time')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['local','compute','audit','render','all'])
    parser.add_argument('--jobs',type=int,default=2);args=parser.parse_args();OUT.mkdir(exist_ok=True)
    if args.action=='local':local()
    if args.action in ('all','compute'):calculate(args.jobs)
    if args.action in ('all','compute','audit','render'):audit()
    if args.action in ('all','render'):
        from step1.plot import draw
        draw(OUT)
