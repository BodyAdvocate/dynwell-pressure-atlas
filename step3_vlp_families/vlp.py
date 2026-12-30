"""Шаг 3. VLP по семействам (ГФ, обводнённость, НКТ, штуцер) с зонами устойчивости.

Запуск из корня репозитория:  python step3_vlp_families/vlp.py all --jobs 4
Код шагов 2 и 2b не меняется, только импортируется. Данные кладутся в step3_vlp_families/data.
Для base, choke20 и water20 карты BG14 берутся готовыми из step2_critical_pi/data.

Метод тот же, что в шаге 2: в каждой точке VLP (стационар при заданном дебите) ищутся все значения
J = PI линейной IPR, при которых стационар теряет устойчивость (апериодически или колебательно),
и каждое окно между ними проверяется спектром. На 400 и 800 ячейках каждое устойчивое окно
перепроверяется полным спектром (S.verify).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import sys,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'step2_critical_pi')]
import numpy as np,pandas as pd
from math import pi
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import splu
import pi as S,compare as C,atlas as A
from atlas import H,ATM

S.OUT=OUT=HERE/'data';D2=ROOT/'step2_critical_pi'/'data'
LAW=70                                   # BG14: Bhagwat и Ghajar 2014, оригинал, гладкий
MESH=(200,400,800)
FAMILY={'gor':'ГФ, м³/м³','water':'Обводнённость, %','tubing':'НКТ, мм','choke':'Штуцер, мм'}
TAGS=[t for f in FAMILY for t in A.GROUP[f]];TAGS=sorted(set(TAGS),key=TAGS.index)
OLD=('base','choke20','water20')         # посчитаны в шаге 2


def qgrid(tag):
    """Дебиты жидкости, ст. м3/сут. Для НКТ шире 62 мм сетка продлена вправо, чтобы захватить минимум VLP."""
    D=A.CASES[tag][2];q=np.r_[4.,5.,6:40:1.,40:100:4.,100:201:20.]
    if D>70:q=np.r_[q,220:301:20.]
    if D>90:q=np.r_[q,325:501:25.]
    return q


def where(name,tag,k,n):
    f=OUT/f'{name}_{tag}_{k}_{n}.csv';return f if f.exists() or tag not in OLD else D2/f'{name}_{tag}_{k}_{n}.csv'
def have(name,tag,k,n):return where(name,tag,k,n).exists()
def load(name,tag,k,n):return pd.read_csv(where(name,tag,k,n))
def done(tag,k,n):return have('stable',tag,k,n) and (n==200 or have('verify',tag,k,n))


def mapjob(job):
    tag,k,n=job
    try:
        if not have('stable',tag,k,n):S.QGRID=qgrid800(tag,k) if n==800 and tag not in OLD else qgrid(tag);S.analyse(job)
        if n>200 and not have('verify',tag,k,n):S.verify(job)
    except Exception as exc:print('map FAILED',job,repr(exc)[:200],flush=True)
    return job


def run(fn,jobs,nproc):
    from concurrent.futures import ProcessPoolExecutor
    if jobs:
        with ProcessPoolExecutor(nproc) as pool:list(pool.map(fn,jobs))

# ---------- Зоны устойчивости вдоль VLP ----------

def zones(tag,k=LAW,n=800):
    """Для каждого дебита: зона ('any' устойчиво при любом J от 0,01 до 100, 'some' при части J, 'none' ни при каком)
    и устойчивость при J = 1. Окна устойчивости берутся из карты после перепроверки полным спектром."""
    v=load('vlp',tag,k,n);v=v[v.issue.isna()|(v.issue=='')].sort_values('q');st=load('stable',tag,k,n);rows=[]
    for r in v.itertuples():
        w=st[np.isclose(st.q,r.q)]
        whole=((w.s_lo<=S.SMIN*(1+1e-6))&(w.s_hi>=S.SMAX*(1-1e-6))).any()
        rows.append(dict(case=tag,k=k,N=n,q=r.q,pwf=r.pwf,pwh=r.pwh,slope=r.slope_fd,zone='any' if whole else ('some' if len(w) else 'none'),
            stable_J1=bool(((w.s_lo<1)&(1<w.s_hi)).any()),J_lo=w.J_lo.min() if len(w) else np.nan,J_hi=w.J_hi.max() if len(w) else np.nan,windows=len(w)))
    return pd.DataFrame(rows)


def transitions(z,col,skip=()):
    """Смены значения col между соседними узлами по дебиту: середина интервала и его полуширина.
    skip: непосчитанные узлы сетки; пара узлов, между которыми есть такой узел, соседней не считается."""
    q=z.q.to_numpy();v=z[col].to_numpy()
    return [dict(q=.5*(q[i]+q[i+1]),half=.5*(q[i+1]-q[i]),frm=v[i],to=v[i+1]) for i in range(len(q)-1) if v[i]!=v[i+1] and not any(q[i]<x<q[i+1] for x in skip)]


def qgrid800(tag,k=LAW):
    """На 800 ячейках новые наборы считаются только около границ, найденных на 400 ячейках: по три узла в каждую
    сторону от каждой смены зоны и от каждой смены устойчивости при J = 1, плюс q = 30."""
    g=qgrid(tag);z=zones(tag,k,400);keep={int(np.argmin(abs(g-30.)))}
    for col in ('zone','stable_J1'):
        for t in transitions(z,col):
            i=int(np.searchsorted(g,t['q']));keep|=set(range(max(0,i-3),min(len(g),i+3)))
    return g[sorted(keep)]


def skipped(tag,k,n):
    """Узлы сетки дебитов, которые на этой сетке по стволу не считались."""
    if tag in OLD:return np.array([])
    g=qgrid(tag);have_q=load('vlp',tag,k,n).q.to_numpy();return np.array([x for x in g if not np.isclose(have_q,x).any()])


def vmin(tag,k=LAW,n=800,ref=None):
    """Минимум VLP: уточнение между соседями узла с наименьшим Рзаб. Если минимум на краю сетки, возвращается None.
    ref: искать в окне ref +- 4 м3/сут (когда на этой сетке вся кривая не считалась)."""
    if ref is not None:
        r=minimize_scalar(lambda q:C.steady(k,n,float(q),tag)[2][0],bounds=(ref-4,ref+4),method='bounded',options=dict(xatol=1e-3));return float(r.x),float(r.fun)
    v=load('vlp',tag,k,n);v=v[v.issue.isna()|(v.issue=='')].sort_values('q').reset_index(drop=True);i=int(v.pwf.idxmin())
    if i in (0,len(v)-1):return None
    r=minimize_scalar(lambda q:C.steady(k,n,float(q),tag)[2][0],bounds=(v.q[i-1],v.q[i+1]),method='bounded',options=dict(xatol=1e-3))
    return float(r.x),float(r.fun)


# ---------- Расчёт во времени с профилями по стволу ----------
BUDGET=900.

def timeprof(job):
    try:return _timeprof(job)
    except Exception as exc:
        print('prof FAILED',job[0],repr(exc)[:200],flush=True);return None


def _timeprof(job):
    """BDF2 как в шаге 2 (S._timerun) плюс снимки состояния каждые snap секунд: давление и доля жидкости по ячейкам."""
    key,k,n,tag,q,J,dt,hours,tol,snap=job;t0=time.time();fin=OUT/f'prof_{key}.npz'
    if fin.exists():return key
    x,a,o,e=C.steady(k,n,float(q),tag);a=S.with_pi(a,o,q,J);pr=a[-1];f=a[2]
    M0,F,u,flags=C.rhs(x,*a);scale=np.maximum(1.,abs(M0))*2e-11*tol;scale[::4]*=1.5e4
    y=x.copy();yp=y;M=M0;old=M0;t=0;reason='run';data=[(0.,*u[:4],0.,u[4],u[6],0,0.)];lu=None;nsteps=hours*3600//dt;every=max(1,snap//dt);snaps=[(0.,x.copy())]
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
        if t%every==0:snaps.append((t*dt/3600,y.copy()))
        if obs[3]<.01*q:reason='вынос < 1 %';break
        if time.time()-t0>BUDGET:reason='лимит счёта';break
    if reason=='run':reason='horizon'
    if snaps[-1][0]<data[-1][0]:snaps.append((data[-1][0],y.copy()))
    P=np.empty((len(snaps),n));Lq=np.empty((len(snaps),n))
    for j,(_,yy) in enumerate(snaps):
        for i in range(n):
            p=yy[4*i+1];P[j,i]=p;Lq[j,i]=1-A.flash(p,yy[4*i+2],363.15-60*(i+.5)/n,f)[0]
    cols='hour pwf pwh qin qout delta_p minv amax iters norm'.split()
    np.savez_compressed(fin,values=np.array(data),columns=np.array(cols),hours=np.array([s[0] for s in snaps]),pressure=P,liquid=Lq,
        meta=json.dumps(dict(key=key,k=k,law=C.NAME[k],N=n,case=tag,q=q,J=J,pres=pr,pwf0=o[0],dt=dt,hours=hours,tol=tol,snap=snap,reason=reason,end=data[-1][0])))
    print('prof',key,reason,round(data[-1][0],2),'h',round(time.time()-t0,1),'s',flush=True);return key


def prof(key):
    z=np.load(OUT/f'prof_{key}.npz');return pd.DataFrame(z['values'],columns=z['columns']),json.loads(str(z['meta'])),z['hours'],z['pressure'],z['liquid']


def prof_jobs(tag='base',k=LAW):
    """Три точки на VLP при J = 1: A далеко в устойчивой зоне, B и C по обе стороны границы устойчивости при J = 1.
    Проверки для B и C: сетка 800, шаг 10 с, допуск Ньютона x0,01."""
    z=zones(tag,k,800);tr=[t for t in transitions(z,'stable_J1') if not t['frm'] and t['to']]
    if not tr:return []
    qb=max(t['q'] for t in tr);jobs=[(f'{tag}_A_400',k,400,tag,60.,1.,20,168,1.,3600)]
    for name,q in (('B',qb+2.),('C',qb-2.)):
        jobs+=[(f'{tag}_{name}_400',k,400,tag,q,1.,20,168,1.,3600),(f'{tag}_{name}_800',k,800,tag,q,1.,20,168,1.,3600),
               (f'{tag}_{name}_400_dt10',k,400,tag,q,1.,10,168,1.,3600),(f'{tag}_{name}_400_tol',k,400,tag,q,1.,20,168,.01,3600)]
    return jobs


def fit_mode(d,sg,om):
    """Подгонка A*exp(s*t)*cos(w*t+f) к отклонению Рзаб на линейном участке (от 2 ч до первого |dP| > 0,2 атм).
    Нужна там, где период больше длины ряда и огибающую по экстремумам не построить."""
    from scipy.optimize import curve_fit
    big=np.flatnonzero(d.delta_p.abs().to_numpy()>.2);end=d.hour.iat[big[0]] if len(big) else d.hour.iat[-1];w=d[(d.hour>=2)&(d.hour<end)]
    if len(w)<50:return np.nan,np.nan,np.nan
    f=lambda t,a,s,o,ph:a*np.exp(s*t)*np.cos(o*t+ph)
    try:
        best=None
        for ph in (0.,1.5,3.,-1.5):
            try:
                p,_=curve_fit(f,w.hour,w.delta_p,p0=(w.delta_p.abs().iat[0],sg,max(om,.05),ph),maxfev=20000);r=float(np.sqrt(np.mean((f(w.hour,*p)-w.delta_p)**2)))
                if best is None or r<best[1]:best=(p,r)
            except RuntimeError:continue
        if best is None:return np.nan,np.nan,np.nan
        return float(best[0][1]),float(120*pi/abs(best[0][2])) if abs(best[0][2])>1e-9 else np.nan,best[1]
    except (ValueError,TypeError):return np.nan,np.nan,np.nan


def prof_summary():
    rows=[]
    for f in sorted(OUT.glob('prof_*.npz')):
        d,m,hh,P,Lq=prof(f.stem[5:]);Pt=S.Point(m['k'],m['N'],m['q'],m['case']);nu,sg,om=Pt.spectrum(1/m['J'],True);r=S.growth(d);tail=d[d.hour>=d.hour.iat[-1]-6]
        sf,pf,rf=fit_mode(d,sg,om) if m['reason']!='horizon' else (np.nan,np.nan,np.nan)
        rows.append(dict(key=m['key'],case=m['case'],law=m['law'],N=m['N'],q=m['q'],J=m['J'],pres=m['pres'],dt=m['dt'],tol=m['tol'],end=m['end'],reason=m['reason'],
            sigma_lin=sg,period_lin=120*pi/om if om>1e-9 else np.nan,nunst=nu,**r,maxdp=float(np.abs(d.delta_p).max()),tail6=float(np.ptp(tail.delta_p)),
            q_end=d.qout.iat[-1],qin_end=d.qin.iat[-1],pwf_end=d.pwf.iat[-1],liq_top_0=Lq[0,-1],liq_top_end=Lq[-1,-1],liq_min=float(Lq.min()),sigma_fit=sf,period_fit=pf,rms_fit=rf))
    t=pd.DataFrame(rows);t['sigma_obs']=t.sigma_time.where(t.reason=='horizon',t.sigma_fit);t['period_obs']=t.period_time.where(t.reason=='horizon',t.period_fit)
    t['decayed']=(t.reason=='horizon')&(t.tail6<1e-6);t['agree']=np.where(t.sigma_obs.notna(),np.sign(t.sigma_lin)==np.sign(t.sigma_obs),(t.sigma_lin<0)==t.decayed);t.to_csv(OUT/'prof.csv',index=False);return t


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--laws',default=str(LAW));ap.add_argument('--mesh',default='200,400,800')
    args=ap.parse_args();laws=[int(x) for x in args.laws.split(',')];mesh=[int(x) for x in args.mesh.split(',')]
    if args.stage in ('map','all'):
        for n in mesh:run(mapjob,[(t,k,n) for k in laws for t in TAGS if not done(t,k,n)],args.jobs)      # 800 после 400: окна берутся по границам на 400
        print('map done',flush=True)
    if args.stage in ('prof','all'):run(timeprof,prof_jobs(),max(1,args.jobs//2));print(prof_summary().to_string(),flush=True)
    if args.stage in ('report','all'):
        import report3;report3.build()
    if args.stage=='psum':print(prof_summary().to_string(),flush=True)
