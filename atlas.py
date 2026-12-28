"""Vertical well, black oil with constant water cut. Synthetic tests, upward flow only."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
from math import pi,exp,log,log10,cos,sqrt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json
import numpy as np
import pandas as pd
from numba import njit
from scipy.linalg import eig,eigvals
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import LinearOperator,eigs,splu
from scipy.signal import find_peaks
import unfpy
from unfpy.pvt.correlations.oil import (rs_Standing_m3m3,bo_Standing_m3m3,co_VB_1MPa,
    mu_dead_oil_Beggs_Robinson_cP,mu_sat_oil_Beggs_Robinson_cP,mu_oil_Vasquez_Beggs_cP)
from unfpy.pvt.correlations.gas import mu_gas_cP,z_gas
from unfpy.pvt.correlations.water import mu_wat_cP,b_wat_m3m3
from unfpy.pvt.correlations.surface_tension import sigma_oil_gas_Nm,sigma_wat_gas_Nm

ATM,DAY,H,g,rg=101325.,86400.,2500.,9.81,.8*1.2217
LAW=['hom','nicklin','shi0','shi','harm','ishii','hk','bg']
LABEL=['Без скольжения','Nicklin','Shi без Fv','Shi с Fv','Harmathy + C₀','Ishii*','Hasan и Kabir*','Bhagwat и Ghajar']
BASE=(100.,0.,62.,10.) # GOR per oil, WC percent, tubing ID mm, choke mm
FAMILY={'gor':[50,75,100,150,200],'water':[0,20,40,60,80],'tubing':[50.3,62,76,100.3],'choke':[6,8,10,14,20]}
CASES={'base':BASE}; GROUP={}
for i,(key,levels) in enumerate(FAMILY.items()):
    GROUP[key]=[]
    for value in levels:
        z=list(BASE);z[i]=float(value);tag='base' if tuple(z)==BASE else key+str(value)
        CASES[tag]=tuple(z);GROUP[key].append(tag)
OUT=Path('report')

def inputs(tag,k):
    r,w,D,d=CASES[tag];return k,r,w/100,D*.001,d*.001

@njit(cache=True)
def flash(p,r,T,f):
    # p in atm absolute. r is gas inventory per stock tank oil, not feed GOR.
    P=p*ATM*1e-6; sat=rs_Standing_m3m3(P,.8,T,.86)
    free=min(r,.5*(r-sat+sqrt((r-sat)**2+.04)));rs=r-free
    pb=10**(1.225+.001648*T-1.769/.86)/1.92*(r/.8)**(1/1.204)
    c=max(.005/max(pb,5.),co_VB_1MPa(r,.8,T,.86,max(pb,5.)))
    bo=bo_Standing_m3m3(rs,.8,T,.86)*exp(-.5*c*(P-pb+sqrt((P-pb)**2+.0004)))
    mu=mu_sat_oil_Beggs_Robinson_cP(rs,mu_dead_oil_Beggs_Robinson_cP(T,.86))
    if P>pb:mu=mu_oil_Vasquez_Beggs_cP(mu,P,pb)
    z=z_gas(T,P,.8,2);bg=z*T/(293.15*p);R=rg/bg
    bw=b_wat_m3m3(P,T);b=bo*(1-f)+f*bw;w=f*bw/b
    L=((860.+rg*rs)*(1-f)+1000.*f)/b
    a=(1-f)*free*bg/(b+(1-f)*free*bg)
    ml=((1-w)*mu+w*mu_wat_cP(P,T,0.))*.001
    s=(1-w)*max(.001,sigma_oil_gas_Nm(P,T-273.15,.86))+w*sigma_wat_gas_Nm(P,T-273.15)
    return a,L,R,s,ml,(1-a)*ml+a*.001*mu_gas_cP(T,P,z,.8),rs,b,bg

@njit(cache=True)
def plus(x,w):
    if x<=-w:return 0.
    if x>=w:return x
    return (x+w)**2/(4*w)

@njit(cache=True)
def ramp(x):
    x=max(0.,min(1.,x));return x*x*(3-2*x)

@njit(cache=True)
def law(k,a,j,L,R,s,ml,D,beta):
    if k==0:return 1.,0.
    if k==1:return 1.2,.35*sqrt(g*D)
    V=(g*s*(L-R)/L**2)**.25;y=R/L;U=.35*sqrt(g*D*(1-y))
    if k in (2,3):
        B=D*D*g*(L-R)/s;K=sqrt(142/sqrt(B)*(sqrt(1+B/(142**2*.008))-1))
        h=min(.025,.24*(1-a));u=abs(j)/(K*V*sqrt(L/R)) if k==3 else 0.
        b=1-plus(1-a-plus(a*(u-1),h),h)
        c=1.2/(1+.2*max(0.,(b-.3)/.7)**2)
        t=.5*(1-cos(pi*min(1.,max(0.,(a-.2)/.2))))
        return c,(1-a*c)*((1-t)*1.53+t*c*K)*V/(a*c*sqrt(y)+1-a*c)
    if k==4:return 1.2,1.53*V
    # Shared diagnostic interpolation, not the authors' full regime maps.
    t=ramp((a-.20)/.10);u=ramp((a-.50)/.20)
    if k==5:return 1.2-.2*sqrt(y),(1-t)*sqrt(2.)*V*(1-a)**1.75+t*((1-u)*U+u*V*sqrt(2.))
    if k==6:return 1.2-.05*u,(1-t)*1.53*V+t*U
    # Bhagwat-Ghajar, vertical upward limit. x = inverse square root of Fanning factor.
    re=max(10.,j*L*D/ml); x=10.
    for i in range(10):
        b=.0001/(3.7*D)+1.256*x/re
        step=(x+4*log10(b))/(1+1.737177927613*1.256/(re*b));x=max(.2*x,x-step)
        if abs(step)<1.e-13:break
    chi=R*beta/(L-(L-R)*beta)
    c1=.2*(1-sqrt(y))*((2.6-beta)**.15-1/x)*(1-chi)**1.5
    w=1/(1+(1000/re)**2);la=sqrt(s/(g*(L-R)))/D
    c2=1. if ml<=.01 else (.434/log10(ml/.001))**.15
    return (2-y*y)*(1-w)+w*(1+c1),U*sqrt(1-a)*c2*min(1.,(la/.025)**.9)

@njit(cache=True)
def invert(k,G,a,L,R,s,ml,D):
    if k!=7:
        c,v=law(k,a,0.,L,R,s,ml,D,0.);j=(G+(L-R)*a*v)/(L-(L-R)*a*c)
        if k!=3 or law(k,a,j,L,R,s,ml,D,0.)[0]==c:return j,c,v
        lo,hi=0.,max(j,abs(G)/R,.1)
        for i in range(55):
            j=(lo+hi)*.5;c,v=law(k,a,j,L,R,s,ml,D,0.)
            if L*j-(L-R)*a*(c*j+v)>G:hi=j
            else:lo=j
        return j,c,v
    lo,hi=0.,1.;b=min(.97,1.16*a);last=res0=0.
    for i in range(65):
        j=G/(L-(L-R)*b);c,v=law(k,a,j,L,R,s,ml,D,b);res=b-a*(c+v/j)
        if abs(res)<3.e-15:return j,c,v
        if res<0:lo=b
        else:hi=b
        b1=b-res*(b-last)/(res-res0) if i and res!=res0 else b-res
        if not lo<b1<hi or i>12:b1=.5*(lo+hi)
        last,res0,b=b,res,b1
    return j,c,v

@njit(cache=True)
def friction(j,rho,mu,D):
    re=max(.00001,rho*abs(j)*D/mu)
    t=(-2.457*log((7/re)**.9+.27*.0001/D))**16
    fd=8*((8/re)**12+(t+(37530/re)**16)**(-1.5))**(1/12)
    return .5*fd*rho*j*abs(j)/D

@njit(cache=True)
def choke(G,x,L,D,d):
    target=G*(D/d)**2/.826;lo,hi=10.,150.
    for _ in range(51):
        p=.5*(lo+hi);vl=(1-x)/L;vg=x*303.15*z_gas(303.15,p*ATM/1e6,.8,2)/(293.15*p*rg)
        y=a=10/p;b=1.
        for i in range(35):
            v=vg/y**.8;e=vl*(1-y)+5*vg*(1-y**.2)
            if 2*e*v>1.25*y*(vl+v)**2:a=y
            elif i==0:break
            else:b=y
            y=(a+b)*.5
        if sqrt(2*p*ATM*e)/(vl+v)>target:hi=p
        else:lo=p
    return p

@njit(cache=True)
def initial(n,q,k,r,f,D,d):
    Q=q/(DAY*pi*D*D/4);rho0=860+140*f;G=(rho0+r*rg*(1-f))*Q
    x=np.empty(3*n+1);x[::3]=G;p=10.;dx=H/n
    for _ in range(40):
        a,L,R,s,ml,m,rs,b,bg=flash(p,r,303.15,f)
        p=.5*(p+choke(G,(r-rs)*rg*(1-f)*Q/G,L,D,d))
    for i in range(n-1,-1,-1):
        T=363.15-60*(i+.5)/n;top=p
        for _ in range(4):
            a,L,R,s,ml,m,rs,b,bg=flash(p,r,T,f)
            jg=(1-f)*(r-rs)*bg*Q;j=jg+b*Q;lo,hi=0.,1.
            for _ in range(45):
                a=.5*(lo+hi);c,v=law(k,a,j,L,R,s,ml,D,jg/j)
                if a*(c*j+v)>jg:hi=a
                else:lo=a
            rho=(1-a)*L+a*R;p=top+.5*dx*(rho*g+friction(j,rho,m,D))/ATM
        x[3*i+1]=p;x[3*i+2]=rs+a*b/((1-f)*(1-a)*bg);p=2*p-top
    return x

@njit(cache=True)
def balance(x,k,r,f,D,d,pr):
    # Alternating face mass flux, centre pressure, centre total gas ratio. Linear PI=1.
    n=len(x)//3;dx=H/n;A=pi*D**2/4;rho0=860+140*f;feed=rho0+rg*r*(1-f)
    rate=x[0]*A*DAY/feed;pw=pr-rate;prev=x[0]*rho0/feed
    M=x.copy();F=np.empty_like(x);lp=lr=lj=lm=0.;minv=1.e6;err=0.;ns=0;ym=0.;amax=0.
    for i in range(n):
        h=3*i;p=x[h+1];z=x[h+2];G=x[h+3];T=363.15-60*(i+.5)/n
        a,L,R,s,ml,m,rs,b,bg=flash(p,z,T,f);rho=(1-a)*L+a*R
        j,c,v=invert(k,G,a,L,R,s,ml,D);vg=c*j+v;vl=(j-a*vg)/(1-a)
        minv=min(minv,vl,vg);ns+=int(ml>.01);ym=max(ym,R/L);amax=max(amax,a)
        err=max(err,abs((L*j-(L-R)*a*vg-G)/G))
        fg=a*vg*R;fl=G-fg;fc=fl*rho0/(rho0+rg*rs*(1-f))
        M[h+1]=rho0/(b+(1-f)*(z-rs)*bg);M[h+2]=M[h+1]*rg*z*(1-f)/rho0
        F[h+1]=(prev-fc)/dx;F[h+2]=(x[h]-G)/dx-F[h+1]
        if i==0:
            j0=invert(k,x[0],a,L,R,s,ml,D)[0]
            F[0]=2*(pw-p)*ATM/dx-rho*g-friction(j0,rho,m,D)+(G-x[0])/dx
        else:
            rm=.5*(rho+lr)
            F[h]=(lp-p)*ATM/dx-rm*g-friction(lj,rm,lm,D)+.5*(x[h-3]-2*x[h]+G)/dx
        prev,lp,lr,lj,lm=fc,p,rho,j,m
    eps=1.e-5*(G+.001);a1=fg+sqrt(fg*fg+eps*eps);a2=fl+sqrt(fl*fl+eps*eps)
    ph=choke(G,a1/(a1+a2),L,D,d)
    F[-1]=2*(p-ph)*ATM/dx-rho*g-friction(j,rho,m,D)+(x[-4]-G)/dx
    return M,F,np.array([pw,ph,rate,fc*A*DAY/rho0,minv,err,ns,ym,amax])


def matrix(x,args):
    n=len(x);h=2e-7*np.maximum(1.,abs(x));off=np.arange(-5,6)[:,None];ij=off+np.arange(n)
    use=(ij>=0)&(ij<n);blocks=np.empty((2,11,n))
    for b in range(11):
        j=np.arange(b,n,11);u=x.copy();v=x.copy();u[j]+=h[j];v[j]-=h[j]
        a=balance(u,*args);z=balance(v,*args);idx=np.clip(off+j,0,n-1)
        for i in range(2):blocks[i][:,j]=(a[i]-z[i])[idx]/(2*h[j])
    return [csc_matrix((v[use],(ij[use],np.broadcast_to(np.arange(n),ij.shape)[use])),shape=(n,n)) for v in blocks]


def steady(tag,k,n,q):
    pars=inputs(tag,k);x=initial(n,float(q),*pars);a=(*pars,200.)
    scale=np.full(len(x),H/n/x[0]);scale[::3]=1/9810
    for _ in range(18):
        M,F,o=balance(x,*a)
        if np.max(abs((F*scale)[1:]))<3e-10:break
        B=matrix(x,a)[1];x[1:]-=splu(B[1:,1:]).solve(F[1:])
    else:raise ArithmeticError('stationary')
    a=(*pars,200.-F[0]*H/(2*n*ATM));M,F,o=balance(x,*a);err=max(abs(F*scale))
    if not (min(x)>0 and o[4]>0 and o[5]<1e-8 and o[8]<1 and err<1e-8 and abs(o[3]-q)<1e-6 and o[1]<149.99):raise ArithmeticError('balance')
    return x,a,o,err


def mode(x,a,full=False,vector=False):
    L,B=matrix(x,a)
    if full:
        J=splu(L).solve(B.toarray())
        if vector:w,V=eig(J)
        else:w=eigvals(J)
    else:
        lu=splu(B);op=LinearOperator(B.shape,matvec=lambda v:lu.solve(L@v),dtype=float)
        out=eigs(op,k=32,which='LM',v0=1.05+np.cos(np.arange(len(x))*.3782),tol=1e-10,return_eigenvectors=vector)
        if vector:w,V=out
        else:w=out
        w=1/w
    i=np.argmax(w.real)
    return (3600*w[i],V[:,i]) if vector else 3600*w[i]


def scan(job):
    tag,k=job;n=200
    grid=np.r_[2:42:2,42:61:2,65:121:5,13.5,14.5,17,19,21,23,25,27,119]
    if tag=='gor75':grid=np.r_[grid,12.5,13.,13.63,13.75,14.25,15.,16.5,17.5,21.16641984]
    if tag=='choke20':grid=np.r_[grid,41:55,90:126:2,105,109,115,117,130:191:5]
    cache={}
    def point(q):
        q=float(q)
        if q not in cache:
            row=dict(case=tag,law=LAW[k],N=n,q=q,issue='')
            try:
                x,a,o,e=steady(tag,k,n,q);w=mode(x,a,full=True)
                row.update(pwf=o[0],pwh=o[1],pres=a[-1],sigma=w.real,omega=abs(w.imag),err=e,
                           min_velocity=o[4],flux_error=o[5],above10cP=o[6],density_ratio=o[7],alpha_max=o[8],max_MPa=max(x[1::3])*ATM/1e6)
            except ArithmeticError as exc:row.update(issue=str(exc),sigma=np.nan)
            cache[q]=row
        return cache[q]['sigma']
    grid=np.unique(grid);vals=[point(q) for q in grid];limits=[]
    for l,h,s,t in zip(grid,grid[1:],vals,vals[1:]):
        if not s*t<0:continue
        while h-l>.025:
            m=(l+h)/2;v=point(m)
            if not np.isfinite(v):break
            if v*s>0:l,s=m,v
            else:h,t=m,v
        if h-l>.025:continue
        q=l-s*(h-l)/(t-s);sigma=point(q)
        if np.isfinite(sigma):limits.append(dict(case=tag,law=LAW[k],q=q,lo=l,hi=h,s_lo=s,s_hi=t,sigma=sigma,omega=cache[q]['omega']))
    print('VLP',tag,LAW[k],len(cache),'missing',sum(bool(v['issue']) for v in cache.values()),[round(r['q'],3) for r in limits],flush=True)
    return list(cache.values()),limits


def run(job):
    # kick: 'mode' sets initial inflow perturbation. 'pulse' varies reservoir pressure for 10 min.
    tag,k,q,n,dt,kick,amp,hours,cap=job
    x,a,o,e=steady(tag,k,n,q);key=f'{tag}_{LAW[k]}_{q:g}_{n}_{dt}_{kick}_{amp:g}'
    y=x.copy();pr=a[-1];D=a[3];rho0=860+140*a[2];A=pi*D**2/4
    if kick=='mode':
        w,v=mode(x,a,vector=True);y+=amp*x[0]/q*(v/v[0]).real
        if max(abs(y/x-1))>.03:raise ValueError('initial perturbation')
    M,F,u=balance(y,*a);scale=np.maximum(1.,abs(M));scale[::3]*=3e-7;scale[1::3]*=2e-11;scale[2::3]*=2e-11
    def stored(m):return m[:-1].reshape(-1,3)[:,1:].sum(axis=0)*(A*H/n)
    inv=stored(M);budget=0.;acc=prev=np.zeros(2);old=M;yp=y;lu=None;data=[];dp=0.;reason='horizon'
    minv=u[4];flux=u[5];maxdp=0.;threshold=np.nan
    for t in range(0,hours*3600+1,dt):
        delta=u[0]-o[0];maxdp=max(maxdp,abs(delta))
        if t>600 and abs(u[2]-q)>=.01*q and np.isnan(threshold):threshold=t/3600
        if cap and np.isfinite(threshold):reason='1pct'
        if not cap or t%60==0 or reason=='1pct':data.append([t/3600,*u[:4],delta,dp,u[8],u[6]])
        if t==hours*3600 or reason=='1pct':break
        dp=amp*np.sin(pi*(t+dt)/600.)**2 if kick=='pulse' and t+dt<600 else 0.
        pars=(*a[:-1],pr+dp);base=(4*M-old)/3 if t else M;h=dt*2/3 if t else dt
        z=2*y-yp;err=norm=np.inf
        for it in range(40):
            if np.min(z)<=0 or not np.isfinite(z).all():break
            b,F,obs=balance(z,*pars);res=b-base-h*F;norm=np.max(abs(res)/scale)
            if norm<1:break
            if lu is None or norm>.35*err or it in (8,16,25):
                L,B=matrix(z,pars);lu=splu(L-h*B)
            z-=lu.solve(res);err=norm
        if not (np.min(z)>0 and np.isfinite(z).all() and norm<1):reason='newton';break
        if min(obs[2:5])<=0 or obs[5]>1e-8 or obs[8]>=1 or obs[1]>=149.99:reason='outside';break
        if not t:lu=None
        liquid=(obs[2]-obs[3])*rho0/DAY
        net=np.array([liquid,A*(z[0]-z[-1])-liquid]);prev,acc=acc,((4*acc-prev)/3 if t else acc)+h*net
        budget=max(budget,max(abs(stored(b)-inv-acc)/inv));minv=min(minv,obs[4]);flux=max(flux,obs[5])
        old,M,yp,y,u=M,b,y,z,obs
    df=pd.DataFrame(data,columns=['hour','pwf','pwh','qin','qout','delta_p','pulse','alpha_max','above10cP'])
    df.to_csv(OUT/(key+'.csv'),index=False,float_format='%.12g')
    result=dict(key=key,case=tag,law=LAW[k],q=q,N=n,dt=dt,kick=kick,amp=amp,target_h=hours,cap=cap,
                pwf0=o[0],pres=pr,end_h=df.hour.iloc[-1],reason=reason,first_1pct=threshold,budget=budget,
                minv=minv,flux_err=flux,maxdp=maxdp,tail_span=np.ptp(df.pwf[df.hour>=df.hour.iloc[-1]-6]))
    print('time',key,reason,round(result['end_h'],3),round(result['tail_span'],7),budget,flush=True)
    return result


def extended():
    jobs=[('choke20',3,119.,n,dt,'mode',.01,h,False) for n,dt,h in [(200,20,144),(200,10,144),(400,20,120),(800,20,108)]]
    jobs+=[('choke20',3,119.,200,20,'pulse',.01,168,False),('choke20',3,108.58964722,200,20,'pulse',.01,96,False),
           ('gor75',7,21.16641984,200,20,'pulse',.01,120,False),('gor75',6,21.16641984,200,20,'pulse',.01,120,False),
           ('base',3,16.75,200,20,'mode',.01,168,False)]
    return jobs


def common():
    return [(tag,k,22.,200,20,'pulse',.01,72,True) for tag in CASES for k in range(8)]


def series(key):return pd.read_csv(OUT/(key+'.csv'))


def cycles(d):
    # Pressure maxima are timed by local parabolas. Shapes retain absolute pressure and amplitude.
    t=d.hour.to_numpy();y=d.pwf.to_numpy();step=t[1]-t[0]
    ids=find_peaks(y,prominence=1e-5,distance=max(2,int(.25/step)))[0]
    ids=ids[t[ids]>.20]
    if len(ids)<2:return pd.DataFrame(),np.empty((0,256))
    shift=.5*(y[ids-1]-y[ids+1])/(y[ids-1]-2*y[ids]+y[ids+1])
    tm=t[ids]+shift*step
    waves=np.interp(tm[:-1,None]+np.diff(tm)[:,None]*np.arange(256)/256,t,y)
    lo=np.array([min(y[i:j+1]) for i,j in zip(ids,ids[1:])]);hi=np.maximum(y[ids[:-1]],y[ids[1:]])
    c=pd.DataFrame(dict(start=tm[:-1],end=tm[1:],period_min=60*np.diff(tm),pmin=lo,pmax=hi,span=hi-lo,mean_p=waves.mean(axis=1)))
    tests=[]
    for j in range(20,len(c)+1):
        sub=c.iloc[j-20:j];s=waves[j-20:j];a=sub.span.mean()
        err=max(np.sqrt(((s-s.mean(axis=0))**2).mean(axis=1)))/a
        v=[np.ptp(sub.span)/a,np.ptp(sub.period_min)/sub.period_min.mean(),np.ptp(sub.mean_p)/a,err]
        tests.append([*v,int(a>=.02 and max(v)<=.01)])
    stat=pd.DataFrame(tests,columns=['span_rel','period_rel','mean_rel','wave_rel','ok20'],index=c.index[19:])
    return c.join(stat),waves


def summarize(z):
    rows=[];frames=[];shapes=[]
    for v in z.itertuples():
        d=series(v.key);c,w=cycles(d);r=dict(key=v.key,cycles=len(c),repeat=False)
        if len(c):
            frames.append(c.assign(key=v.key))
            b=c.iloc[-20:];last=c.iloc[-1];early=c[c.end<=72].tail(10)
            r.update(span=b.span.mean(),period=b.period_min.mean(),mean_p=b.mean_p.mean(),pmin=b.pmin.mean(),pmax=b.pmax.mean(),
                     span72=early.span.mean(),n72=len(early),span_rel=last.span_rel,period_rel=last.period_rel,mean_rel=last.mean_rel,wave_rel=last.wave_rel)
            if v.reason=='horizon' and last.ok20==1 and v.end_h-last.end<1.5*r['period']/60:
                i=np.where(c.ok20.fillna(0).to_numpy()!=1)[0][-1]+1
                r.update(repeat=True,first=c.start.iloc[i-19],confirmed=c.end.iloc[i])
                shapes.append(pd.DataFrame(dict(key=v.key,phase=np.arange(256)/256,pwf=w[-20:].mean(axis=0))))
        rows.append(r)
    pd.concat(frames).to_csv(OUT/'cycles.csv',index=False)
    if shapes:
        p=pd.concat(shapes);p.to_csv(OUT/'waves.csv',index=False)
        w=p.pivot(index='phase',columns='key',values='pwf');ref='choke20_shi_119_200_20_mode_0.01'
        if ref in w:np.sqrt(((w.filter(like='_119_').sub(w[ref],axis=0))**2).mean()).rename('rms_atm').to_csv(OUT/'phase_error.csv')
    z.merge(pd.DataFrame(rows),on='key').to_csv(OUT/'repeat.csv',index=False)


def upper():
    return [('choke20',k,119.,200,20,'pulse',.01,72,False) for k in range(8) if k!=3]


def refine(job):
    tag,k,n,q,full=job
    row=dict(case=tag,law=LAW[k],N=n,q=q,full=full,issue='')
    try:
        x,a,o,e=steady(tag,k,n,q);w=mode(x,a);v=mode(x,a,True) if full else w
        row.update(slow=w.real,sigma=v.real,omega=abs(v.imag),pwf=o[0],pres=a[-1])
    except ArithmeticError as exc:row.update(issue=str(exc))
    return row


def controls():
    v=[(tag,k,n,22.,tag=='water20' and k in (1,5) and n>200) for tag in CASES for k in range(8) for n in (200,400,800)]
    for tag,k,q in [('choke20',3,119.),('choke20',3,108.58964722),('base',3,16.75),('gor75',3,13.63),('gor75',7,21.16641984),('gor75',6,21.16641984)]:
        v.extend((tag,k,n,q,True) for n in (200,400,800))
    return v


def audit():
    import sys,scipy,numba,matplotlib
    s=series('scan');e=series('edges');t=series('time');z=series('long');m=series('mesh');u=series('upper')
    assert unfpy.__version__=='0.2.5'
    assert not s.duplicated(['case','law','q']).any() and s.groupby(['case','law']).ngroups==128
    valid=s.dropna(subset=['sigma']);assert (valid.err<1e-8).all() and (valid.flux_error<1e-8).all()
    assert max(abs(valid.pwf+valid.q-valid.pres))<1e-6 and min(valid.min_velocity)>0
    assert (e.s_lo*e.s_hi<0).all() and (e.hi-e.lo<=.02501).all()
    for tag,k,q,p0,w0 in [('base',3,22.,167.528532,-.14785),('choke20',3,119.,140.130824,.056583),('water20',3,2.,200.548696,19.20222),('gor75',7,21.16641984,177.370393,.620577)]:
        r=s[(s['case']==tag)&(s.law==LAW[k])&np.isclose(s.q,q,atol=1e-8,rtol=0)].iloc[0]
        assert abs(r.pwf-p0)<.001 and abs(r.sigma-w0)<.001,(tag,r)
    assert len(t)==128 and len(z)==len(extended()) and len(u)==7 and len(m)==len(controls())
    allruns=pd.concat([t,z,u]);assert allruns.key.nunique()==len(allruns)
    for v in allruns.itertuples():
        a=series(v.key);assert v.budget<1e-6 and v.minv>0 and v.flux_err<1e-8
        assert np.isfinite(a.to_numpy()).all() and a.hour.is_monotonic_increasing
        assert max(abs(a.pwf+a.qin-v.pres-a.pulse))<1e-6 and max(abs(a.pwf-v.pwf0-a.delta_p))<1e-6
        force=np.where(a.hour<1/6,v.amp*np.sin(pi*a.hour*6)**2,0.) if v.kick=='pulse' else 0.
        assert max(abs(a.pulse-force))<1e-8
        if v.reason=='1pct':assert v.cap and abs(a.qin.iloc[-1]-v.q)>=.01*v.q-1e-7
        if v.reason=='horizon':assert a.hour.iloc[-1]==v.target_h
    summarize(z)
    at22=s[s.q==22].merge(t,on=['case','law','q','N'],validate='one_to_one')
    assert len(at22)==128 and max(abs(at22.pwf-at22.pwf0))<1e-6
    for n in (200,400,800):
        mm=m[(m.N==n)&(m.q==22)][['case','law','slow']].rename(columns={'slow':'slow'+str(n)})
        at22=at22.merge(mm,on=['case','law'],validate='one_to_one')
    at22.to_csv(OUT/'at22.csv',index=False)
    stats=dict(python=sys.version.split()[0],unfpy=unfpy.__version__,numpy=np.__version__,scipy=scipy.__version__,numba=numba.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,
               scenarios=len(CASES),models=len(LAW),full_spectra=len(valid),missing=len(s)-len(valid),edges=len(e),runs=len(allruns),
               completion=allruns.reason.value_counts().to_dict(),budget_max=float(allruns.budget.max()),slow_disagree_200=int((at22.sigma*at22.slow200<0).sum()),
               slow_disagree_800=int((at22.sigma*at22.slow800<0).sum()))
    (OUT/'audit.json').write_text(json.dumps(stats,indent=2),encoding='utf-8');print(stats)


def compute(jobs):
    OUT.mkdir(exist_ok=True)
    assert unfpy.__version__=='0.2.5','Install the pinned unfpy source'
    steady('base',3,200,22.)
    with ProcessPoolExecutor(jobs) as pool:
        for name,fn,tasks in [('long',run,extended()),('upper',run,upper()),('time',run,common()),('mesh',refine,controls())]:
            pd.DataFrame(pool.map(fn,tasks)).to_csv(OUT/(name+'.csv'),index=False)
        v,e=zip(*pool.map(scan,[(tag,k) for tag in CASES for k in range(8)]))
    for name,groups in [('scan',v),('edges',e)]:
        pd.DataFrame([r for b in groups for r in b]).sort_values(['case','law','q']).to_csv(OUT/(name+'.csv'),index=False)


SOURCES=[('Zuber и Findlay. Структура drift-flux, 1965','https://doi.org/10.1115/1.3689137'),
 ('Shi и соавт. Скольжение в скважинах, 2005','https://doi.org/10.2118/84228-pa'),
 ('Fang и соавт. Интерполяция, 2019','https://www.mdpi.com/1996-1073/12/20/3930'),
 ('Harmathy. Скорость всплытия, 1960','https://doi.org/10.1002/aic.690060222'),
 ('Ishii. Относительное движение фаз, 1977','https://doi.org/10.2172/6871478'),
 ('Hibiki. Формулы 11, 12, 13 и 14, 2019','https://doi.org/10.1007/s42757-019-0009-y'),
 ('Hasan и Kabir. Скважины, 1988','https://doi.org/10.2118/15138-pa'),
 ('Hasan, Kabir и Sayarpour, 2010','https://doi.org/10.1016/j.petrol.2010.02.007'),
 ('Bhagwat и Ghajar. Газосодержание, 2014','https://doi.org/10.1016/j.ijmultiphaseflow.2013.11.001'),
 ('Bhagwat. Диссертация, раздел 5, 2015','https://hdl.handle.net/20.500.14446/45233'),
 ('Sachdeva и соавт. Штуцер, 1986','https://doi.org/10.2118/15657-ms'),
 ('unfpy. Библиотека PVT, версия 0.2.5','https://gitverse.ru/khabibullinra/unfpy')]


def render():
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import FuncFormatter,MaxNLocator
    from matplotlib.lines import Line2D
    import textwrap
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#96abb5','axes.grid':True,'axes.axisbelow':True,'grid.color':'#e1e9ed','grid.linewidth':.65,
        'legend.frameon':False,'text.color':'#173448','xtick.color':'#395669','ytick.color':'#395669','axes.labelcolor':'#395669','pdf.fonttype':42})
    S,E,T,R,C,U,M=[series(k) for k in ('scan','edges','at22','repeat','cycles','upper','mesh')]
    checks=json.loads((OUT/'audit.json').read_text());ink='#153448';soft='#456277';teal='#047766';red='#c53c21';vio='#844897'
    cols=['#697681','#25559c','#8a6516','#d03e24','#8c46ab','#13723c','#049c9c','#cc6c11']
    styles=['--','-.',':','-','--','-.','-',':'];pal=['#2160a5','#d3640b','#007c6e','#8a4ba2','#ba3045']
    titles=['ГФ, м³/м³','Обводнённость, %','Внутренний диаметр НКТ, мм','Диаметр штуцера, мм']
    def fmt(x,n=2):return f'{x:.{n}f}'.replace('.',',').replace('-','−') if np.isfinite(x) else 'н/д'
    def num(x):return f'{x:g}'.replace('.',',')
    def label(v):return f'{v.N} / {v.dt} с / '+('форма' if v.kick=='mode' else 'импульс')
    def state(v):return teal if v.sigma<0 else (red if v.omega>1e-5 else vio)
    def read(v):return series(v.key)
    z=R[R.q==119].sort_values(['kick','N','dt'],ascending=[True,True,False]);a=z.iloc[0]
    md=['# Пульсации и устойчивость вертикальной скважины','[Скачать PDF](atlas.pdf)','Размах означает максимум минус минимум за цикл. Темп σ характеризует исходную точку, а не установившуюся амплитуду.']
    pdf=PdfPages(OUT/'atlas.pdf',metadata={'Title':'Устойчивость и пульсации вертикальной скважины','Author':'DynWell • Drift-flux'})
    count=0
    def page(title,sub):
        nonlocal count
        count+=1;f=plt.figure(figsize=(16,11.3));f.text(.045,.946,'DYNWELL     /     ВЕРТИКАЛЬНАЯ СКВАЖИНА                                      DRIFT-FLUX     /     ЧИСЛЕННЫЙ ЭКСПЕРИМЕНТ',color=teal,weight='bold',fontsize=10)
        f.text(.95,.946,f'{count:02d}',ha='right',weight='bold',fontsize=13,color=teal)
        f.text(.045,.884,title,fontsize=23,weight='bold');f.text(.045,.843,sub,fontsize=12,color=soft)
        md.extend([f'## {count}. {title}',sub]);return f
    def save(f,key,note):
        f.text(.045,.032,note,fontsize=10.5,color=soft)
        name=f'{count:02d}_{key}.png';pdf.savefig(f);f.savefig(OUT/name,dpi=125);plt.close(f)
        md.extend([f'![{key}]({name})',note])
    def axis(f,box,title,x='',y=''):
        ax=f.add_axes(box);ax.set_title(title,loc='left',pad=9,fontsize=13,fontweight='bold');ax.set(xlabel=x,ylabel=y)
        for u in [ax.xaxis,ax.yaxis]:u.set_major_formatter(FuncFormatter(lambda v,_:num(v)));u.set_major_locator(MaxNLocator(6))
        return ax
    def table(f,box,head,body,width=None,fs=10):
        ax=f.add_axes(box);ax.axis('off');tab=ax.table(cellText=body,colLabels=head,cellLoc='center',colWidths=width,bbox=[0,0,1,1]);tab.auto_set_font_size(False);tab.set_fontsize(fs)
        for (i,j),cell in tab.get_celld().items():
            cell.set_edgecolor('white');cell.set_facecolor(ink if i==0 else ('#eaf3f4' if i%2 else '#f5f8fa'))
            cell.set_text_props(color='white' if i==0 or False else ink,weight='bold' if i==0 or j==0 else 'normal')
        return tab
    def para(f,y,head,txt):
        f.text(.05,y,head,fontsize=15,weight='bold',color=teal,va='top');f.text(.05,y-.04,textwrap.fill(txt,116),fontsize=12.5,va='top',linespacing=1.35)
    f=page('Становятся ли пульсации одинаковыми?', 'ГФ 100 м³/м³, обводнённость 0 %, НКТ 62 мм, штуцер 20 мм. Исходный дебит 119 ст. м³/сут. Shi с Fv.')
    c=C[C.key==a.key];d=read(a);v72=c[c.end<=72].tail(10)
    lead=f'Размах за последние 20 циклов {fmt(a.span)} атм. Период {fmt(a.period)} мин. Первая подтверждённая серия к {fmt(a.confirmed,1)} ч.' if a.repeat else 'К концу расчёта повторяемость по 20 циклам не подтверждена.'
    f.text(.045,.783,lead,fontsize=15,weight='bold',color=teal);md.append(lead)
    ax=axis(f,[.077,.476,.53,.229],'Как менялось забойное давление','Время, ч','Рзаб, атм абс.')
    ax.fill_between(c.end,c.pmin,c.pmax,color='#e0f0ef');ax.plot(c.end,c.pmax,c=red,lw=1.6,label='Максимум');ax.plot(c.end,c.pmin,c=teal,lw=1.6,label='Минимум');ax.axvline(72,c=soft,ls=':');ax.axvline(a.get('confirmed',np.nan),c=teal,ls='--');ax.legend(loc='upper left');ax.set_xlim(0,a.end_h)
    ax=axis(f,[.687,.476,.264,.229],'До 72 ч размах ещё рос','Конец цикла, ч','Размах, атм');ax.plot(v72.end,v72.span,'o-',c=red,ms=4)
    ax=axis(f,[.077,.118,.395,.224],'Последние четыре часа','Время, ч','Рзаб, атм абс.');u=d[d.hour>=a.end_h-4];ax.plot(u.hour,u.pwf,c=teal,lw=2)
    ax=axis(f,[.555,.118,.396,.224],'Изменение размаха по циклам','Конец цикла, ч','Размах, атм')
    for col,v in zip(pal,z.itertuples()):
        u=C[C.key==v.key];ax.plot(u.end,u.span,c=col,lw=1.8,label=label(v))
    ax.legend(fontsize=8.7,loc='lower right');ax.set(xlim=(0,max(z.end_h)),ylim=(0,1.19*max(z.span)))
    save(f,'pressure','Слева и вверху 200 ячеек, шаг 20 с, старт по ведущей моде. Вертикали: 72 ч и подтверждение по 20 циклам. Здесь порог 1 % не останавливает расчёт.')
    f=page('Повторяемость формы и чувствительность к сетке','Для каждой сетки Рпл задано заново при том же q. Во времени пики сдвигаются, но после совмещения максимумов формы близки.')
    rows=[]
    for v in z.itertuples():
        rows.append([label(v),num(v.end_h),fmt(v.pmin),fmt(v.pmax),fmt(v.span,3),fmt(v.period),fmt(100*v.wave_rel,3),fmt(v.confirmed,1) if v.repeat else 'нет'])
    table(f,[.045,.555,.91,.224],['Ячейки / шаг / старт','Часы','Мин., атм','Макс., атм','Размах','Период, мин','Форма, %','Тест, ч'],rows,[.235,.075,.105,.115,.1,.14,.11,.12],11)
    ax=axis(f,[.076,.238,.394,.214],'По одним часам','Время, ч','Рзаб, атм абс.');ay=axis(f,[.56,.238,.39,.214],'После совмещения максимумов','Доля периода','Рзаб, атм абс.')
    for j,v in enumerate(z.itertuples()):
        u=read(v);c1,w=cycles(u);cut=u[(u.hour>=104)&(u.hour<=107.5)]
        if v.kick=='mode' and v.dt==20:ax.plot(cut.hour,cut.pwf,c=pal[j],lw=1.8,label=f'{v.N} ячеек')
        if v.repeat:ay.plot(np.arange(256)/256,w[-20:].mean(axis=0),color=pal[j],lw=2,ls=styles[j])
    ax.legend(fontsize=9,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.04));ax.set_ylim(top=150);ay.set_xlim(0,1)
    f.text(.045,.126,'Тест по 20 полным циклам. Разброс размаха и периода относительно их средних не более 1 %. Разброс среднего давления',fontsize=11)
    f.text(.045,.099,'и максимальное СКО волны от среднего профиля не более 1 % среднего размаха. Сам размах не менее 0,02 атм.',fontsize=11)
    f.text(.045,.072,'В цикле 256 фазовых отсчётов без масштабирования давления. Время теста указано для окна, после которого критерий сохранялся.',fontsize=11)
    save(f,'repeatability','«Форма» как старт означает начальное отклонение по ведущей моде. «Импульс» означает изменение Рпл на +0,01 атм за 10 мин с возвратом.')
    f=page('Почему пришлось сравнивать корреляции','Это одна динамическая модель с восемью вариантами описания движения фаз, не восемь независимых симуляторов.')
    para(f,.785,'1. Сначала на VLP появились дополнительные границы','У Shi при штуцере 20 мм рост вернулся на участке от 102 до 120 м³/сут. Границы на VLP показывают смену знака темпа роста, а не минимумы давления. Нужно отделить влияние сетки от влияния формулы скольжения.')
    para(f,.637,'2. В уравнениях заменили только закон скорости газа','В drift-flux скорость газа vg = C₀ j + vd. Здесь j = α vg + (1 − α) vl. Параметр C₀ описывает неравномерность распределения фаз, vd задаёт дрейф. Это не разность скоростей газа и жидкости. Изменение α меняет вес смеси и отклик давления.')
    body=[['Без скольжения','C₀ = 1, vd = 0. Предельный случай, фазы движутся вместе.'],['Nicklin','C₀ = 1,2 и vd = 0,35√(gD). Упрощение для крупных пузырей.'],['Shi без Fv','Зависимость от газосодержания сохранена, скоростной переход выключен.'],['Shi с Fv','C₀ зависит также от скорости потока. Меняется и входящий в vd коэффициент.'],['Harmathy + C₀','Скорость всплытия 1,53V. Коэффициент 1,2 задан отдельно.'],['Ishii*','Ветви дрейфа √2 V(1−α)^1,75, U и √2 V. C₀ = 1,2 − 0,2√(ρг/ρж).'],['Hasan и Kabir*','Переход от 1,53V к U. Значение C₀ снижается от 1,20 до 1,15.'],['Bhagwat и Ghajar','Без явной карты режимов. Влияют Re, доли газа, вязкость и натяжение.']]
    table(f,[.045,.171,.91,.328],['Вариант','Как задано скольжение'],body,[.22,.78],11)
    f.text(.05,.123,'V = [gγ(ρж − ρг)/ρж²]^0,25, U = 0,35√[gD(1 − ρг/ρж)]. γ обозначает поверхностное натяжение, α долю газа в сечении.',fontsize=11)
    f.text(.05,.087,'* Для Ishii и Hasan и Kabir использованы свои плавные переходы по α от 0,2 до 0,3 и от 0,5 до 0,7. Это не полные карты режимов.',fontsize=11)
    save(f,'laws','3. После расчёта стационарных точек и их собственных значений проверили движение давления во времени. Ссылки приведены в конце.')
    f=page('Что меняется при отключении скоростного перехода','Штуцер 20 мм, ГФ 100. Отключение Fv в варианте Shi не устраняет скольжение. Оно меняет чувствительность скорости газа к скорости смеси.')
    ax=axis(f,[.08,.538,.395,.222],'VLP на участке перегиба','Дебит, ст. м³/сут','Рзаб, атм абс.');ay=axis(f,[.565,.538,.38,.222],'Где снова растут возмущения','Дебит, ст. м³/сут','σ, 1/ч')
    for k in (2,3):
        u=S[(S['case']=='choke20')&(S.law==LAW[k])];ax.plot(u.q,u.pwf,c=cols[k],label=LABEL[k],lw=2);ay.plot(u.q,u.sigma,c=cols[k],lw=2)
    ax.set(xlim=(75,160),ylim=(137,157));ay.set(xlim=(92,129),ylim=(-3.5,2.1));ay.axhline(0,c=ink,lw=1);ax.legend();ay.axvline(119,ls=':',c=soft)
    ax=axis(f,[.08,.124,.395,.245],'Один импульс, первые три часа','Время от начала, ч','ΔРзаб, атм');tab=[]
    tests=pd.concat([U,z[z.kick=='pulse']])
    for k in range(8):
        v=tests[tests.law==LAW[k]].iloc[0];d=read(v);d=d[(d.hour>=1/6-1e-7)&(d.hour<=3)]
        ax.plot(d.hour,d.delta_p,color=cols[k],lw=1.55,ls=styles[k]);r=S[(S['case']=='choke20')&(S.law==LAW[k])&(S.q==119)].iloc[0]
        tab.append([LABEL[k],fmt(r.pwf),fmt(r.sigma,3),fmt(v.tail_span,4)])
    h=table(f,[.535,.124,.425,.245],['Вариант','Рзаб, атм','σ, 1/ч','Размах, атм'],tab,[.36,.22,.18,.24],9.6)
    for k in range(8):h[k+1,0].set_text_props(color=cols[k])
    f.text(.535,.394,'При 119 м³/сут после импульса. Размах за последние 6 ч.',fontsize=11,weight='bold')
    save(f,'wide','Во всех опытах подбиралось Рпл для q = 119 м³/сут. Шаг 20 с. Расчёт с Fv длиннее остальных, индивидуальное время есть в CSV.')
    f=page('Не всякий рост переходит в постоянные пульсации','Дополнительные проверки прежних рабочих точек. Графики показывают только рассчитанные отсчёты, без продолжения за последнюю точку.')
    other=R[R.q!=119].sort_values('q');rows=[]
    for i,v in enumerate(other.itertuples()):
        ax=axis(f,[.08+.48*(i%2),.563-.314*(i//2),.386,.18],f'{LABEL[LAW.index(v.law)]}, q = {fmt(v.q)} м³/сут','Время, ч','ΔРзаб, атм');d=read(v);ax.plot(d.hour,d.delta_p,c=cols[LAW.index(v.law)],lw=1.15)
        r=M[(M['case']==v.case)&(M.law==v.law)&(M.N==v.N)&np.isclose(M.q,v.q)].iloc[0]
        stop={'1pct':'порог 1 %','horizon':'до конца','outside':'вне модели','newton':'нет сходимости'}[v.reason]
        rows.append([LABEL[LAW.index(v.law)],fmt(v.q),fmt(r.sigma,3),fmt(v.end_h,2),stop,fmt(v.span,3) if v.repeat else 'не подтверждён'])
    table(f,[.055,.052,.89,.115],['Вариант','q, м³/сут','σ, 1/ч','Время, ч','Расчёт','Размах цикла, атм'],rows,[.22,.13,.13,.13,.18,.21],9.7)
    save(f,'other','16,75: ГФ 100, штуцер 10 мм. 21,17: ГФ 75, штуцер 10 мм. 108,59: ГФ 100, штуцер 20 мм. Численный останов не означает остановку скважины.')
    def desc(tag):
        r,w,D,d=CASES[tag];return f'ГФ {num(r)} м³/м³     /     вода {num(w)} %     /     НКТ {num(D)} мм     /     штуцер {num(d)} мм'
    names={key:('База' if key=='base' else next(['ГФ ','Вода ','НКТ ','Штуцер '][i]+num(CASES[key][i])+[' м³/м³',' %',' мм',' мм'][i] for i,tags in enumerate(GROUP.values()) if key in tags)) for key in CASES}
    f=page('Знак роста при одинаковом дебите 22 м³/сут','В ячейках σ в 1/ч. Зелёный означает затухание, красный рост колебаний, фиолетовый рост без колебаний. Меняется один фактор.')
    labels=['Без скол.','Nicklin','Shi без Fv','Shi с Fv','Harmathy','Ishii*','HK*','BG'];rows=[];cellcols=[]
    for tag in CASES:
        sub=T[T['case']==tag].set_index('law').loc[LAW];rows.append([names[tag]]+[fmt(v,3) for v in sub.sigma]);cellcols.append([state(v) for v in sub.itertuples()])
    tbl=table(f,[.043,.151,.915,.635],['Изменение']+labels,rows,[.22]+[.0975]*8,10.2)
    for i,cc in enumerate(cellcols):
        for j,col in enumerate(cc):
            cell=tbl[i+1,j+1];cell.set_facecolor({teal:'#def2e9',red:'#ffebe2',vio:'#f0e6f7'}[col]);cell.set_text_props(color=col,weight='bold')
    f.text(.045,.102,'База: '+desc('base')+'.  HK* = Hasan и Kabir*, BG = Bhagwat и Ghajar.',fontsize=11)
    save(f,'matrix','Для каждой точки выбрано своё Рпл. Это не прогноз при одном давлении пласта. Для 200 ячеек вычислен полный спектр.')
    f=page('Как читать различия между вариантами','Контрольный дебит 22 ст. м³/сут. На рисунке сравниваются знаки σ, а не качество моделей. Взята сетка из 200 ячеек.')
    vals=[]
    for tag in CASES:
        u=T[T['case']==tag];n1=int(((u.sigma>0)&(u.omega>1e-5)).sum());n2=int(((u.sigma>0)&(u.omega<=1e-5)).sum())
        vals.append([names[tag],str(8-n1-n2),str(n1),str(n2),str(int((u.reason=='1pct').sum()))])
    table(f,[.04,.17,.52,.60],['Изменение','Затухание','Рост с T','Без T','Порог 1 %'],vals,[.375,.16,.155,.145,.165],10)
    f.text(.586,.748,'Граница зависит от замыкания',weight='bold',fontsize=14,color=teal)
    f.text(.586,.705,textwrap.fill('В базе у Shi возмущение затухает уже при 22 м³/сут, а у Nicklin, Ishii* и BG растёт. Одинаковый стартовый дебит не означает одинаковое давление пласта.',48),fontsize=11.8,va='top',linespacing=1.28)
    f.text(.586,.535,'Проверка на более мелкой сетке',weight='bold',fontsize=14,color=teal)
    diff=T[T.sigma*T.slow800<0];sent=f'Знак на 200 ячейках отличается от оценки по 32 модам на 800 в {len(diff)} из {len(T)} проверок.'
    if len(diff):
        v=diff.iloc[0];sent+=f' Пример: {names[v["case"]]}, {LABEL[LAW.index(v.law)]}. При 200, 400 и 800 ячейках σ равен {fmt(v.sigma,3)}, {fmt(v.slow400,3)} и {fmt(v.slow800,3)} 1/ч. Это пограничный режим.'
    f.text(.586,.492,textwrap.fill(sent,49),fontsize=11.8,va='top',linespacing=1.28);md.append(sent)
    f.text(.586,.287,'Что измерялось',weight='bold',fontsize=14,color=teal)
    text=f'Среди {len(T)} опытов порог 1 % по притоку достигнут в {int((T.reason=="1pct").sum())}. Оставшиеся рассчитаны до 72 ч. Для теста повторяемости нужны отдельные длинные опыты без порога.'
    f.text(.586,.245,textwrap.fill(text,48),fontsize=11.8,va='top',linespacing=1.28);md.append(text)
    save(f,'signs','T обозначает период. Первые три столбца результатов получены из спектра, последний из расчёта во времени. Число согласных вариантов не является вероятностью.')
    def legend(f,labels,colors,ls):
        handles=[Line2D([],[],color=c,ls=v,lw=2.2) for c,v in zip(colors,ls)][:len(labels)]
        f.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.833),ncol=len(labels),fontsize=10.1,columnspacing=1.3)
    for i,(key,tags) in enumerate(GROUP.items()):
        f=page(titles[i]+'. Как меняется VLP','Каждое поле соответствует одному замыканию. Цвет обозначает значение параметра. Точками отмечены расчётные границы σ = 0.')
        legend(f,[num(v) for v in FAMILY[key]],pal,['-']*5)
        for k in range(8):
            ax=axis(f,[.076+.482*(k%2),.639-.182*(k//2),.391,.118],LABEL[k],'' if k<6 else 'Дебит жидкости, ст. м³/сут','Рзаб, атм')
            for tag,col in zip(tags,pal):
                sub=S[(S['case']==tag)&(S.law==LAW[k])];ed=E[(E['case']==tag)&(E.law==LAW[k])]
                ax.plot(sub.q,sub.pwf,c=col,lw=1.6);ax.scatter(ed.q,np.interp(ed.q,sub.q,sub.pwf),s=27,c=col,ec='white',lw=.5,zorder=5)
            ax.set_xlim(2,190 if key=='choke' else 120);ax.yaxis.set_major_locator(MaxNLocator(4));ax.tick_params(labelsize=9)
        save(f,'factor_'+key,'Давления абсолютные. Масштаб по вертикали свой для каждого замыкания. В следующих листах показаны знак роста и отклик на импульс.')
        f=page(titles[i]+'. Отклик давления на один импульс','Исходный дебит жидкости 22 ст. м³/сут. Отсчёт от конца импульса. Цвет соответствует тому же параметру, что и на предыдущем листе.')
        legend(f,[num(v) for v in FAMILY[key]],pal,['-']*5)
        for k in range(8):
            ax=axis(f,[.076+.482*(k%2),.639-.182*(k//2),.391,.118],LABEL[k],'' if k<6 else 'Время после импульса, ч','ΔРзаб, атм')
            for tag,col in zip(tags,pal):
                r=T[(T['case']==tag)&(T.law==LAW[k])].iloc[0];d=read(r);p=d[d.hour>=1/6-1e-7]
                ax.plot(p.hour-1/6,p.delta_p,c=col,lw=1.15)
                if r.reason=='1pct':ax.scatter(p.hour.iloc[-1]-1/6,p.delta_p.iloc[-1],s=15,color=col,marker='D',zorder=5)
            ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,72);ax.set_xticks([0,.5,1,2,4,8,24,72],['0','0,5','1','2','4','8','24','72']);ax.tick_params(labelsize=8.5)
            ax.set_yscale('symlog',linthresh=.001);ax.set_ylim(-.30,.30);ticks=[-.1,-.001,0,.001,.1];ax.set_yticks(ticks,[num(x) for x in ticks])
        save(f,'pulse_'+key,'Нелинейные шкалы с линейным участком около нуля. Ромб означает первое отклонение притока на 1 %, а не прекращение фонтанирования. Оба знака ΔР показаны.')
    for tag in CASES:
        f=page(names[tag],desc(tag));legend(f,LABEL,cols,styles)
        left=axis(f,[.078,.501,.39,.246],'Какое давление требуется на забое','Дебит жидкости, ст. м³/сут','Рзаб, атм абс.')
        band=axis(f,[.614,.501,.335,.246],'Затухание и рост малых возмущений','Дебит жидкости, ст. м³/сут','')
        trace=axis(f,[.078,.133,.39,.242],'Давление после снятия импульса','Часы после импульса, нелинейная шкала','ΔРзаб, атм')
        rows=[];ss=S[S['case']==tag];ee=E[E['case']==tag];tt=T[T['case']==tag]
        for k,name in enumerate(LAW):
            l=ss[ss.law==name].sort_values('q');b=ee[ee.law==name];r=tt[tt.law==name].iloc[0];d=read(r)
            left.plot(l.q,l.pwf,color=cols[k],ls=styles[k],lw=2.)
            # Use only contiguous successful grid nodes. Do not infer stability across a failed solve.
            x=l.q.to_numpy();mid=np.r_[x[0],(x[1:]+x[:-1])/2,x[-1]]
            for j,v in enumerate(l.itertuples()):
                if not np.isfinite(v.sigma):continue
                band.broken_barh([(mid[j],mid[j+1]-mid[j])],(k-.34,.68),facecolors=state(v),edgecolors='none',antialiased=False)
            if len(b):band.scatter(b.q,[k]*len(b),s=20,color='white',edgecolors=ink,lw=.75,zorder=5)
            p=d[d.hour>=1/6-1e-7];trace.plot(p.hour-1/6,p.delta_p,color=cols[k],ls=styles[k],lw=1.4)
            stop='72' if r.reason=='horizon' else (fmt(r.end_h,2) if r.reason=='1pct' else 'сбой')
            rows.append([labels[k],fmt(r.pwf),fmt(r.sigma,3),stop,' / '.join(fmt(x,1) for x in b.q) if len(b) else 'нет'])
        for ax in [left,band]:ax.set_xlim(2,max(ss.q));ax.axvline(22,c=ink,ls=':',lw=1.4)
        band.grid(False,axis='y');band.set_yticks(range(8),LABEL,fontsize=9.3);band.set_ylim(7.6,-.6)
        trace.set_xscale('symlog',linthresh=1);trace.set_xlim(0,72);trace.set_xticks([0,.5,1,2,4,8,24,72],['0','0,5','1','2','4','8','24','72'])
        trace.set_yscale('symlog',linthresh=.001);trace.set_ylim(-.29,.29);ticks=[-.2,-.01,-.001,0,.001,.01,.2];trace.set_yticks(ticks,[num(x) for x in ticks],fontsize=9.5)
        f.text(.508,.399,'Начальный дебит 22 ст. м³/сут. Границы для всей VLP.',weight='bold',fontsize=12)
        tbl=table(f,[.509,.13,.457,.246],['Модель','Рзаб','σ, 1/ч','Часы','Границы, м³/сут'],rows,[.20,.155,.165,.13,.35],9.4)
        for k in range(8):tbl[k+1,0].set_text_props(color=cols[k])
        f.text(.045,.077,'Зелёный: затухание. Красный: колебательный рост. Фиолетовый: апериодический рост. Белая точка: смена знака σ. Пунктир по вертикали: 22 м³/сут.',fontsize=10.3)
        save(f,'case_'+tag,'Рзаб в атм. Часы от старта до 1 % по притоку либо до 72 ч. ΔРзаб от начального давления. Обе оси отклика линейны только вблизи нуля.')
    f=page('Как читать эти результаты','Геометрия и граничные условия общие. Меняется один параметр за раз. Калибровка по реальным скважинам не проводилась.')
    para(f,.78,'Стационар и устойчивость','Для каждого q на VLP подбирается Рпл = Рзаб + q/PI. В каждом опыте после возмущения Рпл постоянно, приток свободный. PI = 1 ст. м³/(сут·атм). Темп σ равен наибольшей действительной части собственных значений задачи F′v = λM′v для dM/dt = F. Минимум VLP и σ = 0 различны.')
    para(f,.607,'Флюид и ствол','2500 м по вертикали, шероховатость 0,1 мм. Температура задана от 90 до 30 °C. Плотности нефти и газа относительно воды и воздуха 0,86 и 0,8. ГФ на нефть, q по жидкости при 20 °C и 101325 Па. Вода движется с нефтью. Обводнённость по стандартному объёму постоянна, газ в воде не растворяется. Эмульсия не моделируется.')
    para(f,.435,'Штуцер и динамика','За штуцером 10 атм абс. Гомогенное истечение типа Sachdeva с замороженным составом, Cd = 0,826 и k = 1,25. Трение по Churchill. Балансы жидкости и всего газа, общий импульс без конвективного ускорения. Перенос первого порядка, диффузия импульса 0,5 м/с × длина ячейки. Неявный BDF2. Противоток исключён.')
    para(f,.265,'Границы проверки','Для 22 м³/сут импульс равен 0,01 sin²(πt/600) атм при t в секундах от 0 до 600. После снятия расчёт идёт до 1 % по притоку либо 72 ч. В длинных опытах ограничения 1 % нет. «Вне модели» означает выход из области восходящего решения, «нет сходимости» означает численный останов. Ни то ни другое не доказывает прекращение фонтанирования.')
    save(f,'method','Волны описываются усреднёнными величинами по сечению. Это не отслеживание отдельных пробок жидкости и не воспроизведение OLGAS.')
    f=page('Что именно проверено и как это повторить','Результаты относятся к этой численной постановке. Код, таблицы и рисунки позволяют проверить выводы отдельно от текста.')
    para(f,.784,'Данные и точность',f"Рассчитано {len(CASES)} конфигураций по 8 вариантам. На 200 ячейках {checks['full_spectra']} точек с полным спектром, пропусков {checks['missing']}. Локализация смены знака до интервала 0,025 м³/сут. Между узлами могут быть пропущены узкие участки. На сетках 400 и 800 для q = 22 проверялись 32 моды около нуля, а для отдельных точек весь спектр.")
    para(f,.61,'Что импортируется','Из unfpy 0.2.5 взяты PVT: Standing, Vasquez и Beggs, Beggs и Robinson, Kareem, Lee, свойства воды и натяжение. В ячейке хранится запас газа, а не заданный ГФ потока. Поэтому Feed.calc() не заменяет балансы. Обращение Rs, сглаживание насыщения и законы скольжения реализованы отдельно.')
    bg=S[S.law=='bg'];ex=int((bg.max_MPa>18.1).sum())
    para(f,.445,'Ограничения замыканий',f'Для BG в {ex} точках максимум давления в ячейках выше 18,1 МПа. У BG есть скачок поправки при 10 сП, C₀₁ взят внутри веса турбулентной ветви. Для Ishii* отношение плотностей местами больше 0,16. Это экстраполяция. Сравнение не ранжирует схемы по промысловой точности.')
    for j,(title,url) in enumerate(SOURCES):f.text(.05+.477*(j//6),.268-.033*(j%6),title,url=url,color='#175b91',fontsize=11)
    save(f,'sources','Ссылки на первоисточники кликабельны. Перестроение из CSV: python atlas.py render. Полный пересчёт: python atlas.py all --jobs 4.')
    pdf.close();md+=['## Источники']+[f'* [{name}]({url})' for name,url in SOURCES]
    (OUT/'README.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('task',choices=['all','audit','render'],nargs='?',default='all');ap.add_argument('--jobs',type=int,default=2);args=ap.parse_args()
    if args.task=='all':compute(args.jobs)
    audit()
    if args.task!='audit':render()
