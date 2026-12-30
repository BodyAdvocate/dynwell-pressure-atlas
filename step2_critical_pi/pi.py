"""Шаг 2. Критический коэффициент продуктивности (PI).

Запуск из корня репозитория:  python step2_critical_pi/pi.py all --jobs 4
Базовые файлы (atlas.py, compare.py, published.py) не меняются, только импортируются.

Идея. В системе DynWell коэффициент продуктивности J входит в якобиан единственным
элементом: dF[0]/dx[0] = B00(J=1) + kappa*(1 - 1/J). Поэтому характеристическое уравнение
при любом J сводится к  1 + kappa*(1 - s)*g(lambda) = 0,  s = 1/J,
g(lambda) = [(B - lambda*L)^-1]_00  при J = 1.  Границы устойчивости по J в данной рабочей
точке: lambda = 0 (апериодическая) и lambda = i*omega при Im s(omega) = 0 (колебательная).
Результат проверяется прямым расчётом спектра по обе стороны каждой границы.
"""
import sys,json,time,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from math import pi
from scipy.linalg import solve_banded,eigvals
from scipy.optimize import brentq,minimize_scalar
from scipy.sparse import diags
from scipy.sparse.linalg import splu,eigs,LinearOperator
import compare as C,atlas as A
from atlas import H,DAY,ATM

OUT=Path(__file__).resolve().parent/'data'
LAWS=(3,30,31,5,6,70,1)                      # Atlas, S-ref, S-WG, I*, HK*, BG14, Nicklin
TAGS=('base','choke20','water20')
MESH=(200,400,800)
QGRID=np.unique(np.r_[6:40:1.,40:96:4.,96:130:2.,130:201:10.,108.58964722])
SMIN,SMAX=1e-2,1e2                           # s = 1/J, то есть J от 0,01 до 100 ст. м3/(сут*атм)
WGRID=np.logspace(-6.5,0.5,701)              # рад/с, 100 точек на декаду, периоды от 2 с до 230 сут
PRES={'base':(170.,180.,190.,200.,220.),'choke20':(160.,180.,200.,220.,259.246089),'water20':(185.,195.,205.,215.,235.)}


def kappa(a,n):
    k,r,f,D=a[0],a[1],a[2],a[3];rho0=860+140*f
    return 2*ATM/(H/n)*(pi*D*D/4)*DAY/(rho0+A.rg*r*(1-f))


def with_pi(a,o,q,J):
    """Та же рабочая точка при другом J: Рпл = Рзаб + q/J."""
    return (*a[:-3],float(J),0.,o[0]+q/J)


def band(S):
    S=S.tocoo();ab=np.zeros((13,S.shape[0]),complex);ab[6+S.row-S.col,S.col]=S.data;return ab


class Point:
    """Стационар при заданном дебите и всё, что нужно для анализа по J."""
    def __init__(self,k,n,q,tag):
        self.k,self.n,self.q,self.tag=k,n,float(q),tag
        self.x,self.a,self.o,self.err=C.steady(k,n,self.q,tag)
        L,B=C.jac(self.x,self.a,2e-7,True)
        self.kap=kappa(self.a,n);self.Lb=band(L);self.Bb=band(B);N=B.shape[0]
        gi=np.arange(3,N,4);si=np.flatnonzero(np.arange(N)%4!=3);d=B[gi,:][:,gi].diagonal()
        if d.min()<1e-6:raise ArithmeticError('non-positive local derivative')
        self.M=L[si,:][:,si].tocsc()
        self.J=(B[si,:][:,si]-B[si,:][:,gi]@diags(1/d)@B[gi,:][:,si]).tocsc()
        self.e0=np.zeros(N,complex);self.e0[0]=1;self.dense=None
    def g(self,lam):
        return solve_banded((6,6),self.Bb-lam*self.Lb,self.e0)[0]
    def s(self,w):
        return 1+1/(self.kap*self.g(1j*w))
    def static(self):
        return (1+1/(self.kap*self.g(0.))).real
    def hopf(self,grid=None):
        """Все omega > 0 на сетке частот, где s(omega) вещественно и положительно."""
        grid=WGRID if grid is None else grid
        v=np.array([self.s(w) for w in grid]);out=[]
        for i in np.flatnonzero(v.imag[:-1]*v.imag[1:]<0):
            f=lambda lw:self.s(10**lw).imag
            lw=brentq(f,np.log10(grid[i]),np.log10(grid[i+1]),xtol=1e-13);z=self.s(10**lw)
            if abs(z.imag)<1e-6*max(1.,abs(z.real)) and z.real>0:out.append((z.real,10**lw))
        return sorted(out)
    def spectrum(self,s,full=True):
        """Число растущих мод и ведущее собственное число (1/ч) при s = 1/J."""
        shift=self.kap*(1-s)
        if full:
            if self.dense is None:
                lu=splu(self.M);e=np.zeros(self.M.shape[0]);e[0]=1
                self.dense=(lu.solve(self.J.toarray()),lu.solve(e))
            Am=self.dense[0].copy();Am[:,0]+=shift*self.dense[1];w=3600*eigvals(Am)
        else:
            J2=self.J.copy();J2[0,0]=J2[0,0]+shift;lu=splu(J2)
            op=LinearOperator(J2.shape,matvec=lambda v:lu.solve(self.M@v),dtype=float)
            w=3600/eigs(op,k=32,which='LM',v0=1.05+np.cos(np.arange(J2.shape[0])*.3782),tol=1e-10,return_eigenvectors=False)
        lead=w[np.argmax(w.real)]
        return int(np.sum(w.real>1e-7)),lead.real,abs(lead.imag)


def analyse(job):
    """Карта по дебиту для одного закона, случая и сетки."""
    tag,k,n=job;t0=time.time();vlp=[];crit=[];chk=[];stab=[];full=n==200
    for q in QGRID:
        row=dict(case=tag,k=k,law=C.NAME[k],N=n,q=q,issue='')
        try:
            P=Point(k,n,q,tag);h=.02
            up=C.steady(k,n,q+h,tag)[2][0];dn=C.steady(k,n,q-h,tag)[2][0]
            s0=P.static();hp=P.hopf()
            row.update(pwf=P.o[0],pwh=P.o[1],amax=P.o[6],minv=P.o[4],slope_fd=(up-dn)/(2*h),s_static=s0,n_hopf=len(hp))
            c=[(s0,0.,'static')] if s0>0 else []
            c+=[(s,w,'hopf') for s,w in hp]
            for s,w,kind in c:
                crit.append(dict(case=tag,k=k,N=n,q=q,kind=kind,s=s,J=1/s,omega_h=3600*w,period_min=2*pi/w/60 if w else np.nan))
            edges=[SMIN]+sorted(s for s,_,_ in c if SMIN<s<SMAX)+[SMAX]
            for lo,hi in zip(edges,edges[1:]):
                if hi/lo<1+1e-6:continue
                s=np.sqrt(lo*hi);nu,sg,om=P.spectrum(s,full)
                chk.append(dict(case=tag,k=k,N=n,q=q,s=s,J=1/s,s_lo=lo,s_hi=hi,nunst=nu,sigma=sg,omega=om,full=full))
                if nu==0:stab.append(dict(case=tag,k=k,N=n,q=q,s_lo=lo,s_hi=hi,J_lo=1/hi,J_hi=1/lo))
            nu,sg,om=P.spectrum(1.,full);row.update(sigma_J1=sg,omega_J1=om,nunst_J1=nu)
        except (ArithmeticError,ValueError,RuntimeError) as exc:row['issue']=str(exc)[:60]
        vlp.append(row)
    for name,rows in (('vlp',vlp),('crit',crit),('check',chk),('stable',stab)):
        pd.DataFrame(rows).to_csv(OUT/f'{name}_{tag}_{k}_{n}.csv',index=False)
    print('map',tag,C.NAME[k],n,round(time.time()-t0,1),'s',flush=True);return job


def selftest():
    """Проверка представления: J входит только в B[0,0], границы совпадают с прямым спектром."""
    P=Point(3,200,30.,'base');out={}
    for J in (.5,4.):
        B2=C.jac(P.x,with_pi(P.a,P.o,P.q,J),2e-7,True)[1];D=(B2-C.jac(P.x,P.a,2e-7,True)[1]).tocoo()
        big=np.abs(D.data)>1e-6*abs(P.kap);idx=set(zip(D.row[big],D.col[big]))
        assert idx=={(0,0)},idx
        val=D.data[(D.row==0)&(D.col==0)].sum();assert abs(val/(P.kap*(1-1/J))-1)<1e-6,(val,P.kap*(1-1/J))
        M,F,o,_=C.rhs(P.x,*with_pi(P.a,P.o,P.q,J));assert abs(o[0]-P.o[0])<1e-9 and abs(o[2]-P.q)<1e-9
        a2=with_pi(P.a,P.o,P.q,J);ev,_=C.mode(P.x,a2,True);nu,sg,om=P.spectrum(1/J,True)
        assert abs(ev.real-sg)<1e-6*max(1,abs(sg)),(ev,sg);out[f'sigma_J{J}']=sg
    s0=P.static();h=.02;fd=(C.steady(3,200,30+h,'base')[2][0]-C.steady(3,200,30-h,'base')[2][0])/(2*h)
    assert abs(s0+fd)<1e-5,(s0,fd);out.update(s_static=s0,minus_slope_fd=-fd)
    for s,w in P.hopf():
        a,b=P.spectrum(s*.98,True),P.spectrum(s*1.02,True);assert a[0]!=b[0],(s,a,b)
        out.setdefault('hopf',[]).append(dict(s=s,J=1/s,period_min=2*pi/w/60,n_below=a[0],n_above=b[0]))
    a,b=P.spectrum(s0*.98,True),P.spectrum(s0*1.02,True);assert a[0]==b[0]+1,(a,b)
    return out


def verify(job):
    """На 400 и 800 ячейках карта считает 32 моды около нуля и может пропустить быстро растущую моду.
    Каждое окно, заявленное устойчивым, перепроверяется полным спектром. Ниже статического предела окно снимается сразу."""
    tag,k,n=job;t0=time.time()
    if n==200:return job
    c=pd.read_csv(OUT/f'check_{tag}_{k}_{n}.csv');v=pd.read_csv(OUT/f'vlp_{tag}_{k}_{n}.csv').set_index('q');rows=[];keep=[];P=None
    for r in c[c.nunst==0].itertuples():
        row=dict(case=tag,k=k,N=n,q=r.q,s=r.s,s_lo=r.s_lo,s_hi=r.s_hi,nunst_full=np.nan,sigma_full=np.nan,verdict='')
        if r.s_hi<=v.s_static[r.q]*(1+1e-9):row['verdict']='ложное: ниже статического предела'
        else:
            if P is None or P.q!=r.q:P=Point(k,n,r.q,tag)
            nu,sg,om=P.spectrum(r.s,True);row.update(nunst_full=nu,sigma_full=sg,verdict='подтверждено' if nu==0 else 'ложное: пропущена растущая мода')
            if nu==0:keep.append(dict(case=tag,k=k,N=n,q=r.q,s_lo=r.s_lo,s_hi=r.s_hi,J_lo=1/r.s_hi,J_hi=1/r.s_lo))
        rows.append(row)
    pd.DataFrame(keep,columns='case k N q s_lo s_hi J_lo J_hi'.split()).to_csv(OUT/f'stable_{tag}_{k}_{n}.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/f'verify_{tag}_{k}_{n}.csv',index=False)
    print('verify',tag,C.NAME[k],n,len(rows),'окон, подтверждено',len(keep),round(time.time()-t0,1),'s',flush=True);return job


# ---------- Постановка (б): Рпл постоянно, рабочая точка сдвигается вместе с J ----------

def jb(k,n,q,tag,pres):
    """J, при котором линейная IPR с данным Рпл проходит через точку VLP с дебитом q."""
    return q/(pres-C.steady(k,n,float(q),tag)[2][0])


def lead(k,n,q,tag,pres,full):
    P=Point(k,n,q,tag);J=q/(pres-P.o[0]);nu,sg,om=P.spectrum(1/J,full);return nu,sg,om,J,P.o[0]


def fixed(job):
    tag,k,n=job;t0=time.time();full=n<=400
    v=pd.read_csv(OUT/f'vlp_{tag}_{k}_{n}.csv');st=pd.read_csv(OUT/f'stable_{tag}_{k}_{n}.csv')
    v=v[v.issue.isna()|(v.issue=='')].reset_index(drop=True);path=[];crit=[];cr=pd.read_csv(OUT/f'crit_{tag}_{k}_{n}.csv')
    for pres in PRES[tag]:
        d=v[['q','pwf']].copy();d['s']=(pres-d.pwf)/d.q;d['J']=1/d.s;d['state']='нет точки'
        for i,r in d.iterrows():
            if r.s<=0:continue
            if not SMIN<r.s<SMAX:d.at[i,'state']='вне диапазона J';continue
            w=st[st.q==r.q];ok=((w.s_lo<r.s)&(r.s<w.s_hi)).any()
            d.at[i,'state']='устойчива' if ok else 'неустойчива'
        path.append(d.assign(case=tag,k=k,N=n,pres=pres))
        on=d[d.s>0];q=on.q.to_numpy();J=on.J.to_numpy()
        # Касание IPR и VLP: экстремумы J вдоль VLP. Минимум J означает, что ниже него рабочей точки нет.
        for i in range(1,len(q)-1):
            if (J[i]-J[i-1])*(J[i+1]-J[i])<0 and abs(q[i+1]-q[i-1])<25:
                sign=1 if J[i]<J[i-1] else -1
                try:
                    r=minimize_scalar(lambda z:sign*jb(k,n,z,tag,pres),bounds=(q[i-1],q[i+1]),method='bounded',options=dict(xatol=1e-5))
                    Jc=sign*r.fun;crit.append(dict(case=tag,k=k,law=C.NAME[k],N=n,pres=pres,kind='касание, мин. J' if sign>0 else 'касание, макс. J',
                        q=r.x,J=Jc,pwf=pres-r.x/Jc,period_min=np.nan,sigma_at=np.nan,n_low_q=np.nan,n_high_q=np.nan,verified=True,full=True))
                except (ArithmeticError,ValueError,RuntimeError) as exc:pass
        # Колебательная граница: смена состояния между соседними узлами без касания внутри.
        # Уточняется по той же характеристической функции: s_hopf(q) = s_пути(q) на ветви с близкой частотой.
        ext=[c['q'] for c in crit if c['pres']==pres]
        for i in range(len(on)-1):
            a,b=on.state.iat[i],on.state.iat[i+1]
            if {a,b}!={'устойчива','неустойчива'} or any(q[i]<=e<=q[i+1] for e in ext):continue
            ca=cr[(cr.q==q[i])&(cr.kind=='hopf')];cb=cr[(cr.q==q[i+1])&(cr.kind=='hopf')];sa,sb=1/J[i],1/J[i+1];pairs=[]
            for x in ca.itertuples():
                for y in cb.itertuples():
                    if abs(np.log(x.omega_h/y.omega_h))<.35 and (x.s-sa)*(y.s-sb)<0:pairs.append((abs(np.log(x.omega_h/y.omega_h)),x.omega_h/3600,y.omega_h/3600))
            done=False
            for _,wa,wb in sorted(pairs):
                try:
                    def gap(z):
                        P=Point(k,n,z,tag);w0=wa+(wb-wa)*(z-q[i])/(q[i+1]-q[i]);h=P.hopf(np.geomspace(w0/1.6,w0*1.6,49))
                        if not h:raise ArithmeticError('branch lost')
                        sh,w=min(h,key=lambda t:abs(np.log(t[1]/w0)));gap.w=w;return sh-(pres-P.o[0])/z
                    z=brentq(gap,q[i],q[i+1],xtol=1e-4);gap(z);om=gap.w
                    nu,sg,_,Jc,pw=lead(k,n,z,tag,pres,True);lo=lead(k,n,z*.98,tag,pres,True);hi=lead(k,n,z*1.02,tag,pres,True)
                    ok=(lo[0]==0)!=(hi[0]==0)
                    if ok or _==sorted(pairs)[-1][0]:
                        crit.append(dict(case=tag,k=k,law=C.NAME[k],N=n,pres=pres,kind='колебательная',q=z,J=Jc,pwf=pw,period_min=2*pi/om/60,
                            sigma_at=sg,n_low_q=lo[0],n_high_q=hi[0],verified=ok,full=True));done=True
                    if ok:break
                except (ArithmeticError,ValueError,RuntimeError) as exc:continue
            if not done:
                crit.append(dict(case=tag,k=k,law=C.NAME[k],N=n,pres=pres,kind='не уточнена',q=.5*(q[i]+q[i+1]),J=.5*(J[i]+J[i+1]),pwf=np.nan,
                    period_min=np.nan,sigma_at=np.nan,n_low_q=np.nan,n_high_q=np.nan,verified=False,full=True))
    pd.concat(path).to_csv(OUT/f'path_{tag}_{k}_{n}.csv',index=False)
    pd.DataFrame(crit,columns='case k law N pres kind q J pwf period_min sigma_at n_low_q n_high_q verified full'.split()).to_csv(OUT/f'fixedcrit_{tag}_{k}_{n}.csv',index=False)
    print('fixed',tag,C.NAME[k],n,round(time.time()-t0,1),'s',flush=True);return job


def refine(job):
    """Запасной путь для границ, которые не удалось уточнить по характеристической функции:
    корень ведущего собственного числа по полному спектру между двумя соседними узлами карты."""
    tag,k,n=job;t0=time.time();f=OUT/f'fixedcrit_{tag}_{k}_{n}.csv';c=pd.read_csv(f);todo=c.index[c.kind=='не уточнена']
    if not len(todo):return job
    nodes=pd.read_csv(OUT/f'vlp_{tag}_{k}_{n}.csv');nodes=nodes[nodes.issue.isna()].q.to_numpy()
    for i in todo:
        pres=c.pres[i];a=nodes[nodes<c.q[i]].max();b=nodes[nodes>c.q[i]].min()
        try:
            fun=lambda z:lead(k,n,z,tag,pres,True)[1]
            if fun(a)*fun(b)>0:continue
            z=brentq(fun,a,b,xtol=2e-3);nu,sg,om,Jc,pw=lead(k,n,z,tag,pres,True)
            lo=lead(k,n,z*.98,tag,pres,True);hi=lead(k,n,z*1.02,tag,pres,True)
            c.loc[i,['kind','q','J','pwf','period_min','sigma_at','n_low_q','n_high_q','verified']]=['колебательная' if om>1e-9 else 'апериодическая',z,Jc,pw,
                120*pi/om if om>1e-9 else np.nan,sg,lo[0],hi[0],(lo[0]==0)!=(hi[0]==0)]
        except (ArithmeticError,ValueError,RuntimeError):continue
    c.to_csv(f,index=False);print('refine',tag,C.NAME[k],n,len(todo),'границ, осталось',int((c.kind=='не уточнена').sum()),round(time.time()-t0,1),'s',flush=True);return job


# ---------- Прямой расчёт во времени ----------

def timerun(job):
    try:return _timerun(job)
    except Exception as exc:
        print('time FAILED',job[0],repr(exc)[:200],flush=True);return None


def _timerun(job):
    """Неявный BDF2 как в compare.compute_time, но с произвольным J, допуском и продолжением с места остановки."""
    key,k,n,tag,q,J,dt,hours,tol,budget_s=job;t0=time.time()
    x,a,o,e=C.steady(k,n,float(q),tag);a=with_pi(a,o,q,J);pr=a[-1];area=pi*a[3]**2/4;rho0=860+140*a[2]
    M0,F,u,flags=C.rhs(x,*a);scale=np.maximum(1.,abs(M0))*2e-11*tol;scale[::4]*=1.5e4
    ck=OUT/f'time_{key}.ckpt.npz';fin=OUT/f'time_{key}.npz'
    if fin.exists():return key
    if ck.exists():
        z=np.load(ck);y,yp,M,old,data,t,reason=z['y'],z['yp'],z['M'],z['old'],list(map(tuple,z['data'])),int(z['t']),str(z['reason'])
    else:y=x.copy();yp=y;M=M0;old=M0;data=[];t=0;reason='run';data.append((0.,*u[:4],0.,u[4],u[6],0,0.))
    lu=None;nsteps=hours*3600//dt
    while t<nsteps and reason=='run':
        tt=t*dt;dp=.01*np.sin(pi*(tt+dt)/600.)**2 if tt+dt<600 else 0.
        pars=(*a[:-1],pr+dp);base=(4*M-old)/3 if t else M;h=dt*2/3 if t else dt
        z=2*y-yp;err=np.inf;ok=False
        for it in range(40):
            if np.min(z)<=0 or not np.isfinite(z).all():break
            b,F,obs,f2=C.rhs(z,*pars);res=b-base-h*F;norm=np.max(abs(res)/scale)
            if it and norm<1:ok=True;break
            if lu is None or norm>.35*err or it in (8,16,25):
                L,B=C.jac(z,pars);lu=splu(L-h*B)
            z-=lu.solve(res);err=norm
        if not ok:reason='newton';break
        if min(obs[2:5])<=0 or obs[5]>1e-8 or obs[6]>=1 or obs[1]>=149.99:reason='outside';break
        if not t:lu=None
        old,M,yp,y=M,b,y,z;t+=1
        data.append((t*dt/3600,*obs[:4],obs[0]-o[0],obs[4],obs[6],it,norm))
        if obs[3]<.01*q:reason='вынос < 1 %';break
        if time.time()-t0>budget_s:
            np.savez_compressed(ck,y=y,yp=yp,M=M,old=old,data=np.array(data),t=t,reason=reason);return None
    if reason=='run':reason='horizon'
    cols='hour pwf pwh qin qout delta_p minv amax iters norm'.split()
    np.savez_compressed(fin,values=np.array(data),columns=np.array(cols),meta=json.dumps(dict(key=key,k=k,law=C.NAME[k],N=n,case=tag,q=q,J=J,pres=pr,pwf0=o[0],dt=dt,hours=hours,tol=tol,reason=reason,end=data[-1][0])))
    if ck.exists():ck.unlink()
    print('time',key,reason,round(data[-1][0],2),'h',round(time.time()-t0,1),'s',flush=True);return key


def tseries(key):
    z=np.load(OUT/f'time_{key}.npz');return pd.DataFrame(z['values'],columns=z['columns']),json.loads(str(z['meta']))


def growth(d):
    """Темп роста по огибающей: колебания по размаху соседних экстремумов, иначе по |dP|."""
    from scipy.signal import find_peaks
    d=d[d.hour>1.];t=d.hour.to_numpy();y=d.delta_p.to_numpy()
    hi=find_peaks(y)[0];lo=find_peaks(-y)[0]
    if len(hi)>=8 and len(lo)>=8:
        m=min(len(hi),len(lo));amp=np.abs(y[hi[:m]]-y[lo[:m]]);tt=.5*(t[hi[:m]]+t[lo[:m]]);g=(amp>1e-9)&(amp<.3);per=60*np.median(np.diff(t[hi[:m]][g])) if g.sum()>3 else np.nan;kind='колебания'
    else:amp=np.abs(y-y[-1]) if abs(y[-1])<abs(y).max()*.5 else np.abs(y);tt=t;per=np.nan;kind='апериодика'
    ok=(amp>1e-9)&(amp<.3);
    if ok.sum()<6:return dict(kind=kind,sigma_time=np.nan,period_time=per,points=int(ok.sum()))
    tt,amp=tt[ok],amp[ok];cut=tt>=tt[0]+.4*(tt[-1]-tt[0]);sl=np.polyfit(tt[cut],np.log(amp[cut]),1)[0]
    return dict(kind=kind,sigma_time=sl,period_time=per,points=int(cut.sum()))


def op_at(k,n,tag,pres,J,qref):
    """Рабочая точка при заданных Рпл и J, ближайшая к qref."""
    f=lambda q:q-J*(pres-C.steady(k,n,float(q),tag)[2][0])
    grid=np.linspace(.6*qref,1.6*qref,41);v=[f(q) for q in grid]
    i=[i for i in range(40) if v[i]*v[i+1]<0]
    if not i:raise ArithmeticError('no operating point near qref')
    i=min(i,key=lambda i:abs(grid[i]-qref))
    return brentq(f,grid[i],grid[i+1],xtol=1e-9)


def time_jobs():
    jobs=[];B=10**9
    for k in LAWS:                                   # (б) Рпл = 200 атм, по обе стороны колебательной границы
        c=pd.read_csv(OUT/f'fixedcrit_base_{k}_800.csv');c=c[(c.pres==200.)&(c.kind=='колебательная')]
        if not len(c):continue
        c=c.loc[c.q.idxmax()]
        for side,m in (('lo',.9),('hi',1.1)):
            for n in (400,800):
                try:q=op_at(k,n,'base',200.,m*c.J,c.q)
                except (ArithmeticError,ValueError,RuntimeError):continue
                jobs.append((f'b_{k}_{n}_{side}',k,n,'base',q,m*c.J,20,168,1.,B))
                if k in (3,30) and n==800:
                    jobs.append((f'b_{k}_800_{side}_dt10',k,800,'base',q,m*c.J,10,168,1.,B))
                    jobs.append((f'b_{k}_800_{side}_tol',k,800,'base',q,m*c.J,20,168,.01,B))
    for k in (3,30):                                 # (а) рабочая точка сохранена, окно по J
        for q in (20.,30.):
            w=pd.read_csv(OUT/f'stable_base_{k}_800.csv');w=w[w.q==q]
            if not len(w):continue
            w=w.sort_values('J_hi').iloc[-1];Js=[('mid',np.sqrt(max(w.J_lo,.2)*min(w.J_hi,20.)))]
            if w.J_lo>.011:Js.append(('below',.9*w.J_lo))
            if w.J_hi<99:Js.append(('above',1.1*w.J_hi))
            for name,J in Js:
                for n in (400,800):jobs.append((f'a_{k}_{n}_q{q:g}_{name}',k,n,'base',q,J,20,168,1.,B))
    return jobs


def time_summary():
    rows=[]
    for job in time_jobs():
        key,k,n,tag,q,J,dt,hours,tol,_=job
        if not (OUT/f'time_{key}.npz').exists():
            rows.append(dict(key=key,law=C.NAME[k],N=n,q=q,J=J,dt=dt,tol=tol,hours=hours,reason='расчёт не выполнен'));continue
        d,m=tseries(key);P=Point(k,n,q,tag);nu,sg,om=P.spectrum(1/J,True)
        tail=d[d.hour>=d.hour.iat[-1]-6];r=growth(d)
        rows.append(dict(key=key,law=C.NAME[k],N=n,q=q,J=J,pres=m['pres'],dt=dt,tol=tol,hours=hours,end=m['end'],reason=m['reason'],
            sigma_lin=sg,period_lin=120*pi/om if om>1e-9 else np.nan,nunst=nu,**r,tail6=np.ptp(tail.delta_p),q_end=d.qout.iat[-1],
            pwf_end=d.pwf.iat[-1],max_iters=int(d.iters.max()),min_iters=int(d.iters[1:].min())))
    t=pd.DataFrame(rows);t['agree']=np.sign(t.sigma_lin)==np.sign(t.sigma_time);t.to_csv(OUT/'time.csv',index=False);return t


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--only',default='')
    args=ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    jobs=[(t,k,n) for n in MESH for t in TAGS for k in LAWS]
    if args.only:
        t,k,n=args.only.split(',');jobs=[(t,int(k),int(n))]
    if args.stage in ('selftest','all'):
        r=selftest();(OUT/'selftest.json').write_text(json.dumps(r,indent=1));print(json.dumps(r,indent=1))
    if args.stage in ('map','all'):
        todo=[j for j in jobs if args.only or not (OUT/f'stable_{j[0]}_{j[1]}_{j[2]}.csv').exists()]
        with ProcessPoolExecutor(args.jobs) as pool:list(pool.map(analyse,todo))
    if args.stage in ('verify','all'):
        todo=[j for j in jobs if j[2]>200 and (args.only or not (OUT/f'verify_{j[0]}_{j[1]}_{j[2]}.csv').exists())]
        with ProcessPoolExecutor(args.jobs) as pool:list(pool.map(verify,todo))
    if args.stage in ('fixed','all'):
        todo=[j for j in jobs if args.only or not (OUT/f'fixedcrit_{j[0]}_{j[1]}_{j[2]}.csv').exists()]
        with ProcessPoolExecutor(args.jobs) as pool:list(pool.map(fixed,todo))
    if args.stage in ('refine','all'):
        with ProcessPoolExecutor(args.jobs) as pool:list(pool.map(refine,sorted(jobs,key=lambda j:-j[2])))
    if args.stage in ('time','all'):
        with ProcessPoolExecutor(args.jobs) as pool:list(pool.map(timerun,time_jobs()))
        print(time_summary().to_string())
    if args.stage in ('report','all'):
        import report;report.build()
