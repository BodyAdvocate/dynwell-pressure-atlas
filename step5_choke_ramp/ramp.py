"""Шаг 5. Изменение открытия штуцера во времени и гистерезис (S-ref, схема обратного тока шага 4).

Запуск из корня репозитория:
    python step5_choke_ramp/ramp.py map --jobs 4      # 5.1: рабочие точки при постоянном Рпл в зависимости от диаметра штуцера, устойчивость по спектру
    python step5_choke_ramp/ramp.py check --jobs 2    # 5.2: при постоянном диаметре расчёт во времени совпадает с шагом 4
    python step5_choke_ramp/ramp.py one --spec имя    # 5.3, 5.4: один опыт из exps.py с законом d(t); вся серия: queue5.py, см. RUN.md
Код atlas.py, compare.py и шагов 2...4 не меняется, только импортируется. Скважина с произвольным диаметром штуцера
заводится в словарь atlas.CASES в памяти процесса (файл atlas.py не трогается).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import sys,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'step2_critical_pi'),str(ROOT/'step3_vlp_families'),str(ROOT/'step4_backflow')]
import numpy as np,pandas as pd
from math import pi
from scipy.optimize import brentq
import pi as S,compare as C,atlas as A
import back as B

OUT=HERE/'data';LAW=30;JPI=1.
DGRID=np.r_[5:12:.5,12:20.1:1.]                       # мм
PRES=(186.,188.88,190.,192.,195.,200.)                 # атм; 188.88 это точка C базы шагов 3 и 4 (q0 = 18 при штуцере 10 мм)
QSCAN=np.r_[2.,3.,4:40:1.,40:100:3.,100:201:10.]       # ст. м3/сут


def well(d,base='base'):
    """Скважина base с диаметром штуцера d мм. Возвращает метку для compare.steady."""
    z=list(A.CASES[base]);z[3]=float(d);tag=f'{base}@d{float(d):g}';A.CASES[tag]=tuple(z);return tag


def pwf(k,n,q,tag):
    try:return C.steady(k,n,float(q),tag)[2][0]
    except (ArithmeticError,ValueError,RuntimeError):return np.nan


def points(k,n,d,pres,J=JPI,scan=None):
    """Все рабочие точки: пересечения VLP при диаметре d с прямой IPR Рзаб = Рпл - q/J на сетке QSCAN, уточнение brentq."""
    tag=well(d);scan=scan if scan is not None else {q:pwf(k,n,q,tag) for q in QSCAN}
    out=[]
    for P in np.atleast_1d(pres):
        f=lambda q:q-J*(P-pwf(k,n,q,tag));qs=[q for q in QSCAN if np.isfinite(scan[q])]
        v=[q-J*(P-scan[q]) for q in qs]
        for a,b,fa,fb in zip(qs,qs[1:],v,v[1:]):
            if fa*fb<0 and b-a<=10.01:
                try:out.append((float(P),brentq(f,a,b,xtol=1e-9)))
                except ValueError:pass
    return tag,scan,out


def map_job(job):
    k,n,d=job;t0=time.time();rows=[]
    tag,scan,pts=points(k,n,d,PRES)
    for P,q in pts:
        row=dict(law=C.NAME[k],N=n,d=d,pres=P,J=JPI,q=q,issue='')
        try:
            pt=S.Point(k,n,q,tag);nu,sg,om=pt.spectrum(1/JPI,True);s0=pt.static()
            row.update(pwf=pt.o[0],pwh=pt.o[1],amax=pt.o[6],nunst=nu,sigma=sg,omega=om,period_min=(2*pi/om*60 if om>1e-9 else np.nan),s_static=s0,
                       slope=(pwf(k,n,q+.02,tag)-pwf(k,n,q-.02,tag))/.04)
        except (ArithmeticError,ValueError,RuntimeError) as e:row['issue']=str(e)[:60]
        rows.append(row)
    v=pd.DataFrame([dict(law=C.NAME[k],N=n,d=d,q=q,pwf=p) for q,p in scan.items()])
    v.to_csv(OUT/f'vlp_{k}_{n}_d{d:g}.csv',index=False);pd.DataFrame(rows).to_csv(OUT/f'pts_{k}_{n}_d{d:g}.csv',index=False)
    print('map',n,d,len(rows),'points',round(time.time()-t0,1),'s',flush=True);return job


def map_summary(n=400,k=LAW):
    t=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob(f'pts_{k}_{n}_d*.csv')) if os.path.getsize(f)>5],ignore_index=True)
    t=t.sort_values(['pres','d','q']).reset_index(drop=True);t.to_csv(OUT/f'map_{k}_{n}.csv',index=False);return t


# ---------- 5.1: критический диаметр (смена знака ведущего собственного числа верхней рабочей точки) ----------

def upper(k,n,d,pres,qref,J=JPI):
    """Верхняя рабочая точка около qref и её спектр при PI = J."""
    tag=well(d);f=lambda q:q-J*(pres-C.steady(k,n,float(q),tag)[2][0])
    q=brentq(f,max(1.,qref-6),qref+6,xtol=1e-9);pt=S.Point(k,n,q,tag);nu,sg,om=pt.spectrum(1/J,True)
    return q,pt.o[0],nu,sg,om


def crit_job(job):
    k,n,pres=job;t0=time.time();m=pd.read_csv(OUT/f'map_{k}_400.csv');m=m[(m.pres==pres)&(m.s_static<1)].sort_values('d')
    i=np.flatnonzero((m.sigma.values[:-1]<0)&(m.sigma.values[1:]>0));row=dict(law=C.NAME[k],N=n,pres=pres,J=JPI,issue='')
    try:
        if not len(i):raise ArithmeticError('нет смены знака на карте')
        i=i[0];lo=m.d.values[i]-(0 if n==400 else 1.);hi=m.d.values[i+1]+(0 if n==400 else 1.);qr=lambda d:float(np.interp(d,m.d.values,m.q.values))
        g=lambda d:upper(k,n,d,pres,qr(d))[3]
        if g(lo)*g(hi)>0:raise ArithmeticError(f'знак не меняется на {lo:g}...{hi:g} мм')
        d=brentq(g,lo,hi,xtol=2e-3);q,pw,nu,sg,om=upper(k,n,d,pres,qr(d));row.update(d_crit=d,q=q,pwf=pw,sigma=sg,period_min=2*pi/om*60 if om>1e-9 else np.nan)
    except (ArithmeticError,ValueError,RuntimeError) as e:row['issue']=str(e)[:70]
    pd.DataFrame([row]).to_csv(OUT/f'crit_{k}_{n}_p{pres:g}.csv',index=False);print('crit',n,pres,row.get('d_crit'),row['issue'],round(time.time()-t0,1),'s',flush=True);return job


def crit_summary(k=LAW):
    t=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob(f'crit_{k}_*_p*.csv'))],ignore_index=True).sort_values(['pres','N']);t.to_csv(OUT/f'crit_{k}.csv',index=False);return t


# ---------- 5.2, 5.3: расчёт во времени с законом d(t) ----------

COLS=B.COLS+['d']
RAMP=1/60.   # ч: 'скачок' штуцера выполняется линейно за 1 мин (3 шага по 20 с)

def sched(spec):
    """'t1:d1,t2:d2,...' (часы, мм) -> узлы кусочно-линейного закона. Узел с '!' перед диаметром: скачок за RAMP, начиная с t."""
    T=[];D=[]
    for it in spec.split(','):
        t,d=it.split(':');t=float(t)
        if d.startswith('!'):T+= [t,t+RAMP];D+=[D[-1],float(d[1:])]
        else:T.append(t);D.append(float(d))
    return np.array(T),np.array(D)


def exp(name,pres,spec,hours,n=400,dt=20,tol=1.,q0=None,eres=B.ERES,k=LAW,J=JPI,snap=3600):
    key=name+(f'_{n}' if n!=400 else '')+(f'_dt{dt}' if dt!=20 else '')+('' if tol==1 else f'_tol{tol:g}')
    return dict(key=key,k=k,n=n,pres=pres,q0=q0,J=J,dt=dt,hours=hours,tol=tol,snap=snap,eres=eres,spec=spec)


def timerun(job):
    """Как back.timerun (BDF2, дробление шага dt/8 и dt/64, чекпойнт раз в минуту), но диаметр штуцера берётся по закону d(t) в конце шага.
    Старт: стационар при d(0). Если задан q0, то Рпл = Рзаб0 + q0/J (как в шаге 4); иначе q0 ищется как верхняя рабочая точка при заданном Рпл."""
    key,k,n,J,dt,hours,tol,snap,eres=(job[v] for v in 'key k n J dt hours tol snap eres'.split());t0=time.time();fin=OUT/f'prof_{key}.npz';ck=OUT/f'ck_{key}.npz'
    if fin.exists():return key
    T,Dm=sched(job['spec']);tag=well(Dm[0]);q=job['q0']
    if q is None:
        pts=[p for p in points(k,n,Dm[0],job['pres'],J)[2]];q=max(p[1] for p in pts)
    x,a,o,e=C.steady(k,n,float(q),tag);a=S.with_pi(a,o,q,J);pr=a[-1];args=(*a[:7],a[8],a[9])   # k,r,f,D,d,lo,w,J,pb
    M0,F,u=B.rhs(x,*args,pr,eres);scale=np.maximum(1.,abs(M0))*2e-11*tol;scale[::4]*=1.5e4;st=B.Stepper(scale)
    nsteps=int(hours*3600//dt);every=max(1,int(snap//dt))
    if ck.exists():
        c=np.load(ck,allow_pickle=True);y=c['y'];yp=c['yp'];M=c['M'];old=c['old'];t=int(c['t']);data=[tuple(r) for r in c['data']];snaps=[(float(h),s) for h,s in zip(c['sh'],c['sx'])]
    else:
        y=x.copy();yp=y;M=M0;old=M0;t=0;data=[(0.,u[0],u[1],u[2],u[3],u[4],u[5],u[6],u[7],u[8],u[9],0,0,Dm[0])];snaps=[(0.,x.copy())]
    reason='run';last=time.time()
    while t<nsteps and reason=='run':
        tt=t*dt;dp=.01*np.sin(pi*(tt+dt)/600.)**2 if tt+dt<600 else 0.
        dm=float(np.interp((tt+dt)/3600.,T,Dm));pars=(*args[:4],dm*.001,*args[5:],pr+dp,eres);base=(4*M-old)/3 if t else M;h=dt*2/3 if t else dt
        z0=2*y-yp;z0[1::4]=np.maximum(z0[1::4],.2*y[1::4]);z0[2::4]=np.maximum(z0[2::4],.2*y[2::4])
        ok,z,b,obs,it,norm=st.solve(z0,base,h,pars);sub=0
        if not ok:
            for ns in (8,64):
                zz=y;bb=M;sub=ns;st.lu=None
                for s in range(ns):
                    ok,zz,bb,obs,it,norm=st.solve(zz.copy(),bb,dt/ns,pars)
                    if not ok:break
                if ok:break
            z,b=zz,bb;st.lu=None
            if not ok:
                reason='newton: '+(st.msg if st.msg else f'нет сходимости за 40 итераций и при дроблении шага, невязка {norm:.3g} допуска');np.savez(OUT/f'fail_{key}.npz',y=y,yp=yp,M=M,old=old,t=t);break
        if obs[5]>=1 or obs[1]>=149.99 or obs[10]>1e-8:reason='outside';break
        if obs[6]<-1e-6:reason='газ вниз';break
        if not t:st.lu=None
        old,M,yp,y=M,b,y,z;t+=1
        data.append((t*dt/3600,*obs[:10],it,sub,dm))
        if t%every==0:snaps.append((t*dt/3600,y.copy()))
        if time.time()-last>60:
            np.savez(ck,y=y,yp=yp,M=M,old=old,t=t,data=np.array(data),sh=np.array([s[0] for s in snaps]),sx=np.array([s[1] for s in snaps]));last=time.time()
    if reason=='run':reason='horizon'
    if snaps[-1][0]<data[-1][0]:snaps.append((data[-1][0],y.copy()))
    np.savez_compressed(fin,values=np.array(data),columns=np.array(COLS),hours=np.array([s[0] for s in snaps]),states=np.array([s[1] for s in snaps]),
        meta=json.dumps(dict(key=key,k=k,law=C.NAME[k],N=n,q0=float(q),J=J,pres=float(pr),pwf0=float(o[0]),dt=dt,hours=hours,tol=tol,snap=snap,eres=eres,spec=job['spec'],reason=reason,end=data[-1][0],args=[float(v) for v in args])))
    if ck.exists():ck.unlink()
    print('ramp',key,reason,round(data[-1][0],2),'h',round(time.time()-t0,1),'s',flush=True);return key


def load(key):
    z=np.load(OUT/f'prof_{key}.npz');return pd.DataFrame(z['values'],columns=z['columns']),json.loads(str(z['meta'])),z['hours'],z['states']


def check_jobs():
    # постоянный диаметр 10 мм: те же расчёты, что в шаге 4 (точка B базы без обратного тока и точка C с обратным током после 132 ч)
    return [exp('chk_const_q21',None,'0:10',48,q0=21.),exp('chk_const_q18',None,'0:10',140,q0=18.)]


def check_summary():
    rows=[]
    for j,old in zip(check_jobs(),('chk_base_q21_400','base_q18_400')):
        d,m,hh,X=load(j['key']);o,mo,ho,Xo=B.load(old);N=len(d);o=o.iloc[:N]
        rows.append(dict(key=j['key'],old=old,hours=d.hour.iat[-1],steps=N-1,nback_steps=int((d.nback>0).sum()),sub=int(d['sub'].sum()),
            **{'d_'+c:float(np.max(abs(d[c].values-o[c].values))) for c in ('pwf','pwh','qin','qout','amax','zback')},
            d_state=float(max(np.max(abs(X[i]-Xo[i])) for i in range(min(len(X),len(Xo))-1))),reason=m['reason']))
    t=pd.DataFrame(rows);t.to_csv(OUT/'check.csv',index=False);return t


def run(fn,jobs,nproc):
    from concurrent.futures import ProcessPoolExecutor
    if jobs:
        with ProcessPoolExecutor(nproc) as pool:list(pool.map(fn,jobs))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--mesh',default='400');ap.add_argument('--spec',default='');ap.add_argument('--d',default='')
    a=ap.parse_args();OUT.mkdir(exist_ok=True)
    if a.stage=='map':
        ds=[float(v) for v in a.d.split(',')] if a.d else list(DGRID)
        jobs=[(LAW,int(n),d) for n in a.mesh.split(',') for d in ds if not (OUT/f'pts_{LAW}_{int(n)}_d{d:g}.csv').exists()]
        run(map_job,jobs,a.jobs)
        for n in a.mesh.split(','):print(map_summary(int(n)).to_string())
    elif a.stage=='crit':
        jobs=[(LAW,int(n),P) for n in a.mesh.split(',') for P in PRES[1:] if not (OUT/f'crit_{LAW}_{int(n)}_p{P:g}.csv').exists()]
        run(crit_job,jobs,a.jobs);print(crit_summary().to_string())
    elif a.stage=='check':
        run(timerun,check_jobs(),a.jobs);print(check_summary().T.to_string())
    elif a.stage=='one':
        import exps;timerun(exps.EXPS[a.spec])
