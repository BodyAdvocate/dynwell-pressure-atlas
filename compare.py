"""Vertical sensitivity study. Based on the four-component stencil of regimes.py."""
import atlas as A, published as P
from atlas import H,DAY,ATM,flash,choke,friction,g
from math import pi,sqrt,cos
from numba import njit
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import csc_matrix,diags
from scipy.sparse.linalg import splu,eigs,LinearOperator
from scipy.linalg import eigvals
from scipy.optimize import brentq

OUT=Path('authors_data')
NAME={1:'Nicklin',3:'Atlas',4:'Harm+C',5:'I*',6:'HK*',7:'BG*',30:'S-ref',31:'S-WG',32:'S-lin',33:'S-hard',34:'S-tabcos',35:'S-noF',
      50:'I-cubic',51:'I-linear',52:'I-cos',70:'BG14',80:'I+MI',81:'HK88-R',82:'HK10-R',83:'HK153-R',84:'HK-swarm',85:'HK88-U'}

@njit(cache=True)
def coeff(k,a,jg,jl,L,R,s,ml,D,lo,w,lock=-1,mg=0.):
    j=jg+jl;flag=0
    if k==1:c,v=1.2,P.nicklin62(0.,D)
    elif k==4:c,v=1.2,P.harmathy60(L,R,s)
    elif k<8:c,v=A.law(k,a,j,L,R,s,ml,D,jg/j)
    elif 30<=k<=35:
        c,v=P.shi05(a,j,L,R,s,D,k==31,k in (32,33),k in (33,34),0. if k==35 else 1.)
    elif 50<=k<=52:
        c,b=P.ishii77(0,a,L,R,s,D);_,t=P.ishii77(1,a,L,R,s,D);_,r=P.ishii77(2,a,L,R,s,D)
        u=min(1.,max(0.,(a-lo)/w));v1=A.ramp((a-.2)/.1)
        if k==50:u=u*u*(3-2*u)
        if k==52:u=.5*(1-cos(pi*u))
        v=(1-v1)*b+v1*((1-u)*t+u*r)
    elif k==70:c,v=P.bg14(a,j,jg/j,L,R,s,ml,D)
    elif k>=80:
        cf=1.5 if k in (81,85) else 1.53
        flag=P.mi84(jg,jl,L,R,s,ml,D)[0] if k==80 else P.hk_bounds(jg,jl,L,R,s,ml,D,cf,k==85)[0]
        reg=flag if lock<0 else int(lock)
        if k==80:c,v=P.ishii77(reg,a,L,R,s,D)
        elif k in (81,83,85):
            if reg==3:
                # Algebraic encoding of holdup, NOT a physical HK drift velocity.
                c,v=1.,jg/P.film_holdup(jg,jl,L,R,ml,mg)-j
            else:c,v=P.hk88(reg,L,R,s,D,cf)
        else:c,v=P.hks_branch(reg,jg,jl,a,L,R,s,D,k==84)
    else:raise ValueError('unknown law')
    return c,v,flag

@njit(cache=True)
def alpha(k,jg,jl,L,R,s,mu,D,lo=.50,w=.20,mg=0.):
    left=0.;right=1.
    for _ in range(53):
        a=.5*(left+right);c,v,reg=coeff(k,a,jg,jl,L,R,s,mu,D,lo,w,-1,mg)
        if a*(c*(jg+jl)+v)>jg:right=a
        else:left=a
    return a,c,v,reg

@njit(cache=True)
def bottom(k,G,a,L,R,s,mu,D,lo,w):
    # Independent inflow-face solve, same law as on the outgoing face.
    if k>=80:
        # Only used where the inflow section remains bubbly. Other bottom regimes are excluded.
        c,v,_=coeff(k,a,0.,G/L,L,R,s,mu,D,lo,w,0)
        jg=a*(c*G/L+v)/(1-a*c*(1-R/L));jl=(G-jg*R)/L
        if (P.mi84(jg,jl,L,R,s,mu,D)[0] if k==80 else P.hk_bounds(jg,jl,L,R,s,mu,D,1.5 if k in (81,85) else 1.53,k==85)[0])!=0:raise ValueError('bottom not bubbly')
        return jg+jl
    l=0.;r=G/R
    for _ in range(50):
        jg=.5*(l+r);jl=(G-jg*R)/L;c,v,_=coeff(k,a,jg,jl,L,R,s,mu,D,lo,w)
        if jg>a*(c*(jg+jl)+v):r=jg
        else:l=jg
    return jg+jl

@njit(cache=True)
def inflow_pressure(rate,pr,pi0,pb):
    # pb=0: linear IPR. Composite Vogel only for pr>pb, oil, PI above bubble point.
    p=pr-rate/pi0
    if p>=pb or pb==0:return p
    m=1.8*(pb-p)/pb
    if m>1 or pr<=pb:raise ValueError('outside composite IPR')
    return pb*(sqrt(.04+3.2*(1-m))-.2)/1.6

@njit(cache=True)
def seed(n,q,k,r,f,D,d,lo,w):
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
            mg=.001*A.mu_gas_cP(T,p*ATM/1e6,A.z_gas(T,p*ATM/1e6,.8,2),.8) if k in (81,83,85) else 0.
            a=alpha(k,jg,jl,L,R,s,ml,D,lo,w,mg)[0];rho=(1-a)*L+a*R
            p=top+.5*dx*(rho*g+friction(jl+jg,rho,m,D))/ATM
        x[4*i+1]=p;x[4*i+2]=rs+a*b/((1-f)*(1-a)*bg);x[4*i+3]=jg;p=2*p-top
    return x

@njit(cache=True)
def rhs(x,k,r,f,D,d,lo,w,lock,J,pb,pr):
    # Variables: G_in, p, inventory GOR, jg_out, ..., G_out. Zero storage for algebraic jg.
    n=len(x)//4;dx=H/n;area=pi*D**2/4;rho0=860+140*f;feed=rho0+A.rg*r*(1-f)
    rate=x[0]*area*DAY/feed;pw=inflow_pressure(rate,pr,J,pb);prev=x[0]*rho0/feed
    M=x.copy();F=np.empty_like(x);lp=lr=lj=lm=0.;minv=margin=1e6;err=amax=0.
    flags=np.empty(n,np.int8)
    for i in range(n):
        h=4*i;p=x[h+1];z=x[h+2];jg=x[h+3];G=x[h+4];T=363.15-60*(i+.5)/n
        a,L,R,s,ml,m,rs,b,bg=flash(p,z,T,f);rho=(1-a)*L+a*R
        fg=jg*R;fl=G-fg;jl=fl/L;j=jl+jg
        mg=.001*A.mu_gas_cP(T,p*ATM/1e6,A.z_gas(T,p*ATM/1e6,.8,2),.8) if k in (81,83,85) else 0.
        c,v,flag=coeff(k,a,jg,jl,L,R,s,ml,D,lo,w,lock[i],mg)
        flags[i]=flag
        if k>=80 and lock[i]>=0 and lock[i]!=flag:margin=-1.
        if k in (7,70):flags[i]=int(ml>.01)
        if k==51:flags[i]=int(a>lo)+int(a>lo+w)
        if 30<=k<=35:
            dh=D*sqrt(g*(L-R)/s);K=P.ku_table(dh);fv=0. if k==35 else 1.
            if k in (32,33):K=sqrt(142/dh*(sqrt(1+dh**2/(142**2*.008))-1))
            else:
                for edge in (4.,10.,14.,20.,28.,50.):flags[i]+=1 if dh>edge else 0
            fvel=fv*abs(j)/(K*P.V(L,R,s)*sqrt(L/R))
            if k!=31 and a*max(1.,fvel)>.3:
                if a*fvel>=1:flags[i]+=24
                elif fvel>1:flags[i]+=8
            if k not in (33,34):flags[i]+=32*(int(a>(.06 if k==31 else .2))+int(a>(.21 if k==31 else .4)))
        vg=c*j+v;minv=min(minv,jl/(1-a),vg);amax=max(amax,a)
        fc=fl*rho0/(rho0+A.rg*rs*(1-f))
        M[h+1]=rho0/(b+(1-f)*(z-rs)*bg);M[h+2]=M[h+1]*A.rg*z*(1-f)/rho0;M[h+3]=0.
        F[h+1]=(prev-fc)/dx;F[h+2]=(x[h]-G)/dx-F[h+1];F[h+3]=jg-a*vg
        err=max(err,abs(F[h+3]))
        if i==0:
            j0=bottom(k,x[0],a,L,R,s,ml,D,lo,w)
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
    n=len(x);h=eps*np.maximum(1.,abs(x))
    if args[0]==70:h[3::4]=np.minimum(h[3::4],.05*x[3::4])
    off=np.arange(-6,7)[:,None];ij=off+np.arange(n)
    use=(ij>=0)&(ij<n);blocks=np.empty((2,13,n))
    for b in range(13):
        j=np.arange(b,n,13);u=x.copy();v=x.copy();u[j]+=h[j];v[j]-=h[j]
        a=rhs(u,*args);z=rhs(v,*args);idx=np.clip(off+j,0,n-1)
        if check and (min(a[2][7],z[2][7])<=0 or not np.array_equal(a[3],z[3])):raise ArithmeticError('FD across switch')
        for i in range(2):blocks[i][:,j]=(a[i]-z[i])[idx]/(2*h[j])
    return [csc_matrix((v[use],(ij[use],np.broadcast_to(np.arange(n),ij.shape)[use])),shape=(n,n)) for v in blocks]


def steady(k,n,q,tag='water20',lo=.5,w=.2):
    pars=(*A.inputs(tag,k),lo,w);x=seed(n,float(q),*pars);a=(*pars,np.full(n,-1,np.int8),1.,0.,200.)
    scale=np.full(len(x),H/n/x[0]);scale[::4]=1/9810;scale[3::4]=1.
    for _ in range(20):
        M,F,o,flags=rhs(x,*a)
        if np.max(abs((F*scale)[1:]))<3e-10:break
        B=jac(x,(*pars,flags,1.,0.,200.))[1];x[1:]-=splu(B[1:,1:]).solve(F[1:])
    else:raise ArithmeticError('no consistent branch')
    a=(*pars,flags,1.,0.,200.-F[0]*H/(2*n*ATM));M,F,o,mask=rhs(x,*a);err=max(abs(F*scale))
    if not (min(x)>0 and o[4]>0 and o[5]<1e-8 and o[6]<1 and err<1e-8 and abs(o[3]-q)<1e-6 and o[1]<149.99 and (k<80 or not mask[0]) and np.array_equal(flags,mask)):raise ArithmeticError('balance')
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
    return 3600*w[np.argmax(w.real)],np.min(d)



# Only oil in the Vogel comparison. Preserve the current point and pres by calibrating J.
def capacity(p,pr,pb):return pr-p if p>=pb else pr-pb+pb/1.8*(1-.2*p/pb-.8*(p/pb)**2)


def bubblepoint(gor):return 10**(1.225+.001648*363.15-1.769/.86)/1.92*(gor/.8)**(1/1.204)/.101325


def ipr(a,q,p,kind):
    if kind=='L':return a
    assert not a[2] and a[-1]>0
    pb=bubblepoint(a[1])
    assert a[-1]>pb and abs(A.rs_Standing_m3m3(.101325*pb,.8,363.15,.86)-a[1])<1e-8
    J=q/capacity(p,a[-1],pb);assert abs(inflow_pressure(q,a[-1],J,pb)-p)<1.e-8
    return (*a[:-3],J,pb,a[-1])


def compute_time(job):
    key,k,n,q,dt,hours,case,ipr_type=job
    width={'narrow':.10,'narrow16':.10,'broad':.30}.get(key,.20)
    low=round(.60-width/2,4)
    x,a,o,e=steady(k,n,q,case,low,width);a=ipr(a,q,o[0],ipr_type);y=x.copy();pr=a[-1];area=pi*a[3]**2/4;rho0=860+140*a[2]
    M,F,u,flags=rhs(y,*a);scale=np.maximum(1.,abs(M))*2e-11;scale[::4]*=1.5e4
    def store(m):return m[:-1].reshape(-1,4)[:,1:3].sum(axis=0)*(area*H/n)
    inv=store(M);budget=0.;acc=prev=np.zeros(2);old=M;yp=y;lu=None;data=[];dp=0.;reason='horizon'
    minv=u[4];flux=u[5];it=0;norm=0.;cross=0
    for t in range(0,hours*3600+1,dt):
        data.append((t/3600,*u[:4],u[0]-o[0],u[4],u[6],dp,it,norm))
        if t%86400==0:print(key,t/3600,'span',np.ptp([row[5] for row in data[-(21600//dt+1):]]),flush=True)
        if t==hours*3600:break
        dp=.01*np.sin(pi*(t+dt)/600.)**2 if t+dt<600 else 0.
        pars=(*a[:-1],pr+dp);base=(4*M-old)/3 if t else M;h=dt*2/3 if t else dt
        z=2*y-yp;err=np.inf;ok=False
        for it in range(40):
            if np.min(z)<=0 or not np.isfinite(z).all():break
            b,F,obs,f2=rhs(z,*pars);res=b-base-h*F;norm=np.max(abs(res)/scale)
            if it and norm<1:ok=True;break
            if lu is None or norm>.35*err or it in (8,16,25):
                L,B=jac(z,pars);lu=splu(L-h*B)
            z-=lu.solve(res);err=norm
        if not ok:reason='newton';break
        if min(obs[2:5])<=0 or obs[5]>1e-8 or obs[6]>=1 or obs[1]>=149.99:reason='outside';break
        if obs[7]<0:reason='regime';break
        cross+=int(np.count_nonzero(flags!=f2));flags=f2
        if not t:lu=None
        liquid=(obs[2]-obs[3])*rho0/DAY
        net=np.array([liquid,area*(z[0]-z[-1])-liquid]);prev,acc=acc,((4*acc-prev)/3 if t else acc)+h*net
        budget=max(budget,max(abs(store(b)-inv-acc)/inv));minv=min(minv,obs[4]);flux=max(flux,obs[5])
        old,M,yp,y,u=M,b,y,z,obs
    d=pd.DataFrame(data,columns='hour pwf pwh qin qout delta_p minv amax pulse iters norm'.split())
    assert (d.iters.iloc[1:]>0).all() and budget<1e-7
    np.savez_compressed(OUT/(key+'.npz'),values=d.values,columns=d.columns.to_numpy(dtype=str),xend=y)
    v=dict(key=key,k=k,law=NAME[k],N=n,q=q,dt=dt,hours=hours,ipr=ipr_type,J=a[-3],pres=pr,pwf0=o[0],end=d.hour.iat[-1],reason=reason,
           budget=budget,minv=minv,flux=flux,cross=cross,tail6=np.ptp(d.delta_p[d.hour>=d.hour.iat[-1]-6]),qout_min=min(d.qout))
    pd.DataFrame([v]).to_csv(OUT/(key+'.csv'),index=False);print('end',key,reason,v['end'],v['tail6'],budget,flush=True);return v


def jobs():
    return [(key,k,n,119.,dt,h,'choke20',ip) for key,k,n,dt,h,ip in [
        ('base',3,200,20,168,'L'),('ref',30,200,20,168,'L'),('ref4',30,400,20,96,'L'),('fit',31,200,20,96,'L'),
        ('lin',32,200,20,144,'L'),('hard',33,200,20,144,'L'),('nof',35,200,20,72,'L'),('ref10',30,200,10,144,'L'),
        ('fit4',31,400,20,96,'L'),('ref8',30,800,20,96,'L'),('hard8',33,800,20,168,'L'),('lin8',32,800,20,168,'L'),('vog',30,200,20,168,'V'),('baseV',3,200,20,168,'V')]]+[(key,k,800,q,20,96,'choke20','L') for key,k,q in [('common',30,114.18210101064096),('commonW',31,113.64040402175874)]]+[(key,50,n,22.,20,168,'water20','L') for key,n in [('narrow',800),('mid',800),('broad',800),('narrow16',1600)]]

@njit(cache=True)
def roots(k,a,G,L,R,s,mu,D,mg,lo,w,jg,res=128):
    # Scan the physical interval, verify every zero candidate. Never count a sign jump as a root.
    lim=G/R;hits=1;last=jg;xx=lim*1.e-12
    c,v,_=coeff(k,a,xx,(G-R*xx)/L,L,R,s,mu,D,lo,w,-1,mg)
    ff=xx-a*(c*(xx+(G-R*xx)/L)+v)
    for i in range(1,res+1):
        r=lim*(1-1.e-12)*(i/res)**2;l=xx;jl=(G-r*R)/L
        c,v,_=coeff(k,a,r,jl,L,R,s,mu,D,lo,w,-1,mg);fr=r-a*(c*(r+jl)+v)
        xx=r
        if fr*ff<0 and not l-1e-10<=jg<=r+1e-10:
            for _ in range(48):
                m=.5*(l+r);jl=(G-m*R)/L
                c,v,_=coeff(k,a,m,jl,L,R,s,mu,D,lo,w,-1,mg);fm=m-a*(c*(m+jl)+v)
                if ff*fm>0:l=m
                else:r=m
            if abs(fm)<1e-9 and min(abs(m-jg),abs(m-last))>1.e-8:hits+=1;last=m
        ff=fr
    return hits


def profile(x,args,res=128):
    k,r,f,D,d,lo,w,lock,J,pb,pr=args;n=len(x)//4;rows=[]
    for i in range(n):
        p,z,jg,G=x[4*i+1:4*i+5];T=363.15-60*(i+.5)/n
        a,L,R,s,ml,m,rs,b,bg=flash(p,z,T,f);jl=(G-R*jg)/L;j=jg+jl
        mg=.001*A.mu_gas_cP(T,p*ATM/1e6,A.z_gas(T,p*ATM/1e6,.8,2),.8)
        c,v,reg=coeff(k,a,jg,jl,L,R,s,ml,D,lo,w,-1,mg)
        aa,cc,vv,ll=alpha(k,jg,jl,L,R,s,ml,D,lo,w,mg);rho=L-(L-R)*a
        count=roots(k,a,G,L,R,s,ml,D,mg,lo,w,jg,res)
        mi=P.mi84(jg,jl,L,R,s,ml,D);hk=P.hk_bounds(jg,jl,L,R,s,ml,D,1.50,k==85)
        film=k in (81,83,85) and reg==3
        rows.append(dict(depth=(n-i-.5)*H/n,p=p,a=a,jg=jg,jl=jl,C0=np.nan if film else c,vd=np.nan if film else v,
          vg=jg/a,vl=jl/(1-a),L=L,R=R,ratio=R/L,mu=ml,s=s,Re=L*j*D/ml,dstar=D*sqrt(g*(L-R)/s),
          grav=g*rho,fric=friction(j,rho,m,D),reg=reg,MI=mi[0],HK=hk[0],SC=mi[2],reversal=mi[3],entrainment=mi[4],
          voiderr=abs(aa-a),roots_min=count,regcheck=ll==reg,localflux=abs(jg-a*(c*j+v)),hk_small=.345*sqrt(g*D*(1-R/L))<1.5*P.V(L,R,s)))
    return pd.DataFrame(rows)


def trial(job):
    tag,k,n,q,lo,w,ip,full,prof=job
    row=dict(case=tag,k=k,law=NAME[k],N=n,q=q,lo=lo,width=w,ipr=ip,full=full,issue='')
    try:
        x,a,o,e=steady(k,n,q,tag,lo,w);a=ipr(a,q,o[0],ip)
        row.update(pwf=o[0],pwh=o[1],pres=a[-1],J=a[-3],pb=a[-2],err=e,amax=o[6],minv=o[4])
        if prof:
            d=profile(x,a,512 if k>=80 else 128)
            d.to_csv(OUT/f'{tag}_{k}_{n}_profile.csv',index=False)
            row.update(multi=int(sum(d.roots_min>1)),maxroots=max(d.roots_min),voiderr=max(d.voiderr),reg_change=int(sum(~d.regcheck)),
                       extrap16=int(sum(d.ratio>.16)),extrap40=int(sum(d.dstar>40)),extrapBG=int(sum(d.p*.101325>18.1)),lowRe=int(sum(d.Re<=8000)))
            if k in (82,84) and row['multi']:raise ArithmeticError('multiple roots, HKS')
        if k in (82,84):raise ArithmeticError('unverified regime weights')
        ev,den=mode(x,a,full);w2,_=mode(x,a,False,1e-7)
        row.update(sigma=ev.real,omega=abs(ev.imag),period=120*pi/abs(ev.imag) if abs(ev.imag)>1e-7 else np.nan,
                   slow_check=w2.real,derivative=den,dsigma=abs(w2.real-ev.real),conditional=k>=80)
    except (ArithmeticError,ValueError,RuntimeError) as exc:row['issue']=str(exc)
    return row


def panels():
    data=[]
    for tag,q,ks in [('choke20',119.,[3,30,31,32,33,34,35,80,81,82]),('water20',22.,[1,4,5,6,50,51,52,70,80,81,82,83,84]),
                     ('gor75',21.16641984,[6,7,70,80,81,82])]:
        for n in (200,400,800):
            for k in ks+[85]:data.append((tag,k,n,q,.50,.20,'L',True,n==800))
    for n in (200,400,800):
        for k in (3,30,31):data.append(('choke20',k,n,119.,.5,.2,'V',True,False))
    return data


def smoothing():
    return [('water20',k,n,22.,round(mid-width/2,5),width,'L',n==200 or (n==800 and (mid==.60 or width==.20)),False)
            for n in (200,800,1600) for k in (50,51,52) for mid in (.55,.575,.60,.625,.65,.675,.70) for width in (.10,.15,.20,.25,.30)]


def scans():
    return [('choke20',k,200,float(q),.5,.2,'L',True,False) for k in (3,30,31,32,33,34,35)
            for q in np.unique(np.r_[70:141:2,95:129:1,108.58964722])]


def same_res(job):
    n,k,ipr_type=job;tag='choke20';pr=steady(3,n,119.,tag)[1][-1]
    # Local root in [105,130], not an enumeration of all operating points.
    pb=bubblepoint(100.) if ipr_type=='V' else 0.
    def mismatch(q):return q-capacity(steady(k,n,q,tag)[2][0],pr,pb)
    q=brentq(mismatch,105.,130.,xtol=1e-10);x,a,o,e=steady(k,n,q,tag);a=(*a[:-3],1.,pb,pr)
    assert abs(q-capacity(o[0],pr,pb))<1e-7 and abs(inflow_pressure(q,pr,1.,pb)-o[0])<1e-7
    ev,d=mode(x,a,True);w,_=mode(x,a,False,1e-7)
    return dict(N=n,k=k,law=NAME[k],ipr=ipr_type,pres=pr,J=1.,q=q,pwf=o[0],sigma=ev.real,omega=abs(ev.imag),dsigma=abs(ev.real-w.real),derivative=d)


def matched():return [(n,k,ip) for n in (200,800) for k in (3,30,31,32,33,34,35) for ip in ('L','V')]


def series(key):
    with np.load(OUT/(key+'.npz')) as z:return pd.DataFrame(z['values'],columns=z['columns'])


def timed():
    rows=[];cycles=[];waves=[]
    for job in jobs():
        key=job[0];r=pd.read_csv(OUT/(key+'.csv')).iloc[0].to_dict();d=series(key)
        assert abs(d.hour.iat[-1]-r['end'])<1e-8 and np.isfinite(d.values).all() and min(d.iters[1:])>=1 and max(d.norm)<1
        assert min(d.minv)>0 and min(d.qin)>0 and min(d.qout)>0 and r['budget']<1.e-7
        c,y=A.cycles(d);r.update(cycles=len(c),repeat=False,case=job[6])
        if job[1]==50:r['width']={'narrow':.1,'narrow16':.1,'broad':.3}.get(key,.2)
        if len(c):cycles.append(c.assign(key=key))
        if len(c)>=20 and c.ok20.iat[-1]==1 and r['reason']=='horizon' and (r['end']-c.end.iat[-1])*60<1.5*c.period_min.iat[-1]:
            j=np.flatnonzero(c.ok20.fillna(0).values!=1)[-1]+1;b=c.tail(20)
            r.update(repeat=True,span=b.span.mean(),period=b.period_min.mean(),confirmed=c.end.iat[j],wave_error=b.wave_rel.iat[-1])
            waves.append(pd.DataFrame(dict(key=key,phase=np.arange(256)/256,pwf=y[-20:].mean(axis=0))))
        rows.append(r)
    table=pd.DataFrame(rows);table.to_csv(OUT/'time.csv',index=False)
    pd.concat(cycles).to_csv(OUT/'cycles.csv',index=False)
    if waves:pd.concat(waves).to_csv(OUT/'waves.csv',index=False)
    return table


def tests():
    OUT.mkdir(exist_ok=True)
    L,R,s,mu,D=800.,40.,.025,.003,.062
    assert abs(P.nicklin62(1.,D)-1.4729596123971456)<1e-13
    assert abs(P.harmathy60(L,R,s)-.19987206037690958)<1e-13
    # HK 1988: approximate velocities quoted for air/water, 2 inches; not pressure-gradient validation.
    LL,RR,sd,m,diam=997.,1.2,.072,.00089,.0508
    lim=brentq(lambda u:P.hk_bounds(0.,u,LL,RR,sd,m,diam)[-1],.1,10.)
    ja=-P.hk_bounds(0.,.1,LL,RR,sd,m,diam)[3]
    assert abs(lim-3.6)<.12 and abs(ja-15)<.6
    # SPE 121351: supplied rounded velocities in ft/s. Not a test of the 2010 map.
    B=(.30*(4.672-2.218)+.25*.6952)/.70;v=P.average(.6952,1.765,2.218,B);a=2.218/(1.2*4.672+v)
    assert abs(B-1.3)<1.e-12 and abs(v-1.6235)<.0003 and abs(a-.3067)<1.e-4
    t=P.hk_film(8.,.3,L,R,s,mu,.000014,D,4.e6,.005)
    assert 0<t['entrained']<1 and t['gradient']>g*t['core_density'] and t['film_test']
    assert abs(t['alpha']-P.film_holdup(8.,.3,L,R,mu,.000014))<1.e-14
    assert P.hk_gradient(1,.5,2.,L,R,D,.005,10.)==g*420+2*.005*4/D*400+10.
    for x,y in zip([1,2,4,10,14,20,28,39,50,70],[0,0,1.,2.1,2.5,2.8,3.,3.1,3.2,3.2]):assert abs(P.ku_table(float(x))-y)<1e-12
    for a1 in (.12,.2,.29,.4,.7,.9):
        c,vd=P.shi05(a1,.1,L,R,s,D,True);assert c==1. and abs(vd-P.shi05(a1,4.,L,R,s,D,True)[1])<1e-13
        j=1.4;beta=.6;re=L*j*D/mu
        F=brentq(lambda h:h+4*np.log10(.0001/(3.7*D)+1.256*h/re),.1,30.)
        c,vd=P.bg14(a1,j,beta,L,R,s,mu,D);chi=R*beta/(L*(1-beta)+R*beta)
        c1=.2*(1-sqrt(R/L))*((2.6-beta)**.15-1/F)*(1-chi)**1.5
        assert abs(c-(2-(R/L)**2+(1+c1)*(re/1000)**2)/(1+(re/1000)**2))<1e-12
    drop=P.bg14(.4,1.,.5,L,R,s,.010000001,D)[1]/P.bg14(.4,1.,.5,L,R,s,.010,D)[1]
    assert .87<drop<.89
    for w in (0.,.03,.4,.75,.9):
        b=165.;pr=259.;pi0=1.017;p=pr-w*pr
        assert abs(inflow_pressure(pi0*capacity(p,pr,b),pr,pi0,b)-p)<1e-9
    from unfpy.reservoir.ipr import IPRVogel
    lib=IPRVogel();lib.p_res_atma=259.;lib.pb_atma=bubblepoint(100.)
    lib.p_test_atma=200.;lib.q_test_sm3day=59.;lib.fw_perc=0.
    delta=max(abs(lib.calc_q_liq_sm3day(p)-capacity(p,259.,lib.pb_atma)) for p in np.linspace(0,259,101))
    assert delta<1.e-10
    h=.45359237/.3048
    for x in (10.,49.,51.,150.):
        y=.00673*x**1.7 if x<50 else 17.1*np.log10(x)-23.2
        assert abs(P.hk_bounds(sqrt(h*y/R),sqrt(h*x/L),L,R,s,mu,D,1.5,True)[2])<1.e-10
    # Local cross-section tests, not fitted data.
    rows=[]
    for L,R,s,mu,D in [(997.,1.2,.072,.00089,.0508),(800.,40.,.025,.003,.062)]:
        for jl in (.09,.2,.5,2.,4.):
            for jg in (.01,.1,.2,.4,1.,2.,4.,6.,10.,16.,25.):
                for k in (1,4,30,31,70,80,81,82,85):
                    a0,c0,vd,branch=alpha(k,jg,jl,L,R,s,mu,D,.50,.20,.000015)
                    diff=abs(a0*(c0*(jg+jl)+vd)-jg);assert diff<1e-9
                    film=k in (81,85) and branch==3
                    rows.append(dict(k=k,law=NAME[k],L=L,R=R,s=s,mu=mu,D=D,jg=jg,jl=jl,reg=branch if k>=80 else -1,
                                alpha=a0,C0=np.nan if film else c0,vd=np.nan if film else vd,err=diff))
    z=pd.DataFrame(rows);assert z.query('k==80').reg.nunique()==4 and z.query('k==81').reg.nunique()==5
    z.to_csv(OUT/'sections.csv',index=False)
    # Molvik Table 10.3, quantities read from a plot. Fixed surface properties as a SCREEN, not a loop simulator.
    bench=[(12,.15,.18),(12,.48,.17),(12,.78,.12),(12,.89,.1),(30,.06,.32),(30,.26,.29),(30,.58,.22),
           (61,.04,.51),(61,.15,.49),(61,.42,.40)];out=[]
    for q,w,obs in bench:
        jg=q/(pi*.1524**2/4*3600);jl=jg*w/(1-w);r=dict(Qg=q,water_over_total=w,jg=jg,jl=jl,observed=obs)
        for k in (3,30,31):r[NAME[k]]=alpha(k,jg,jl,1000.,1.165,.072,.001,.1524)[0]
        out.append(r)
    pd.DataFrame(out).to_csv(OUT/'molvik.csv',index=False)
    return dict(section_tests=len(z),max_residual=max(z.err),SPE121351_alpha=a,SPE121351_v=v,
                HK_air_water_dispersion=lim,HK_air_water_annular=ja,HK_film_example=t,BG10_ratio=drop,unfpy_vogel_error=delta)

def width_limit(n):
    def rate(w,full=False):
        x,a,o,e=steady(50,n,22.,'water20',.60-.5*w,w)
        return mode(x,a,full)[0].real
    w=brentq(rate,.10,.30,xtol=2e-6)
    return dict(N=n,center=.6,width=w,lower=.60-.5*w,upper=.60+.5*w,sigma_full=rate(w,True),
                minus=rate(w-.005),plus=rate(w+.005))


def root_check():
    rows=[]
    for k in (80,81,82,84,85):
        x,a,o,e=steady(k,800,22.,'water20')
        for res in (512,2048,8192):
            d=profile(x,a,res)
            rows.append(dict(k=k,law=NAME[k],scan=res,multiple=sum(d.roots_min>1),three=sum(d.roots_min>=3),maximum=d.roots_min.max()))
    pd.DataFrame(rows).to_csv(OUT/'roots_check.csv',index=False)


def audit():
    import json,platform,scipy,numba
    read=lambda name:pd.read_csv(OUT/(name+'.csv'))
    result=tests();t=timed();p=read('panel');f=read('fixed_pr');z=read('scan');s=read('smooth');c=read('critical')
    assert [len(i) for i in (p,f,z,s,c,t)]==[len(panels()),len(matched()),len(scans()),len(smoothing()),2,len(jobs())]
    assert z.sigma.notna().all() and s.sigma.notna().all() and f.sigma.notna().all()
    assert (t.reason=='horizon').all() and (t.end==t.hours).all() and max(t.flux)<1e-8
    assert (c.minus<0).all() and (c.plus>0).all() and max(abs(c.sigma_full))<1.e-5
    assert (f.groupby('N').pres.nunique()==1).all()
    for key,k in [('common',30),('commonW',31)]:
        a=t[t.key==key].iloc[0];b=f.query('N==800 and k==@k and ipr=="L"').iloc[0]
        assert abs(a.pres-b.pres)<1e-6 and abs(a.q-b.q)<1e-6
    a=t[t.key=='base'].iloc[0]
    assert abs(a.span-10.877055)<.0001 and abs(a.period-56.847586)<.001
    result.update(python=platform.python_version(),unfpy=A.unfpy.__version__,numpy=np.__version__,pandas=pd.__version__,
        numba=numba.__version__,scipy=scipy.__version__,panel=len(p),panel_sigma=int(p.sigma.count()),issues=p.issue.value_counts().to_dict(),
        scan=len(z),fixed=len(f),smooth=len(s),smooth_full=int(s.full.sum()),time=len(t),repeat=int(t.repeat.sum()),
        steps=int(sum(t.end*3600/t['dt'])),budget=max(t.budget),flux=max(t.flux),max_dsigma=max(i.dsigma.max() for i in (p,f,z,s)))
    text=json.dumps(result,indent=2,ensure_ascii=False,default=lambda x:x.item());print(text);(OUT/'audit.json').write_text(text+'\n',encoding='utf8')


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['all','tests','panel','smooth','scan','fixed','critical','time','audit'])
    ap.add_argument('--jobs',type=int,default=2);args=ap.parse_args();stage=args.stage
    OUT.mkdir(exist_ok=True)
    if stage=='tests':print(tests());return
    if stage=='audit':audit();return
    with ProcessPoolExecutor(args.jobs) as pool:
        for name,fn,items in [('panel',trial,panels()),('smooth',trial,smoothing()),('scan',trial,scans()),('fixed',same_res,matched()),
                              ('critical',width_limit,[800,1600]),('time',compute_time,jobs())]:
            if stage not in ('all',name):continue
            print(name,len(items),flush=True);rows=list(pool.map(fn,items))
            if name=='time':timed()
            else:pd.DataFrame(rows).to_csv(OUT/('fixed_pr.csv' if name=='fixed' else name+'.csv'),index=False)
            if name=='panel':root_check()
    if stage=='all':audit()


if __name__=='__main__':main()
