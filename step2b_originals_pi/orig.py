"""Шаг 2b. Критический PI по оригинальным методикам с картами режимов: I+MI, HK88-U, HK88-R.

Запуск из корня репозитория:  python step2b_originals_pi/orig.py all --jobs 4
Код шага 2 (step2_critical_pi/pi.py) не меняется, только импортируется. Данные кладутся в step2b_originals_pi/data.

Отличие оригиналов от адаптаций I* и HK*: режим течения в ячейке выбирается по карте авторов скачком.
Стационар и спектр считаются при режимах, закреплённых за ячейками (как в compare.py). Расчёт во времени
идёт в двух вариантах: с закреплёнными режимами до первой смены режима в любой ячейке и со свободной картой.
"""
import sys,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'step2_critical_pi')]
import numpy as np,pandas as pd
from math import pi
from scipy.sparse.linalg import splu
import pi as S,compare as C
from atlas import H

S.OUT=OUT=HERE/'data'
WELLS={'base':(80,85,81),'choke20':(80,85),'water20':(80,85)}      # I+MI, HK88-U, HK88-R
TLAWS=(80,85)
BUDGET=330.                              # с на один расчёт во времени
REG={80:{0:'пузырьковый',1:'пробковый',2:'перемешанный',3:'кольцевой'},85:{0:'пузырьковый',1:'пробковый',2:'перемешанный',3:'кольцевой'}}


def jobs_for(wells,mesh=S.MESH):
    return sorted([(t,k,n) for t in wells for k in WELLS[t] for n in mesh],key=lambda j:-j[2])


def layout(job):
    """Режимы по стволу в стационаре: сколько ячеек в каждом режиме."""
    tag,k,n=job;rows=[]
    v=pd.read_csv(OUT/f'vlp_{tag}_{k}_{n}.csv');v=v[v.issue.isna()]
    for q in v.q:
        try:
            x,a,o,e=C.steady(k,n,float(q),tag);f=np.asarray(a[-4]);ch=np.flatnonzero(np.diff(f)!=0)
            rows.append(dict(case=tag,k=k,N=n,q=q,n0=int((f==0).sum()),n1=int((f==1).sum()),n2=int((f==2).sum()),n3=int((f==3).sum()),
                             fronts=len(ch),front_depth_m=';'.join(f'{H*(1-(i+1)/n):.0f}' for i in ch)))
        except (ArithmeticError,ValueError,RuntimeError):continue
    pd.DataFrame(rows).to_csv(OUT/f'layout_{tag}_{k}_{n}.csv',index=False);return job


def robust(job):
    """У оригиналов стационар существует не при каждом дебите, поэтому корень по дебиту ищется делением отрезка
    с обходом дебитов без стационара. Граница задаётся вилкой между ближайшими дебитами с разным числом растущих мод."""
    tag,k,n,i=job;t0=time.time();c=pd.read_csv(OUT/f'fixedcrit_{tag}_{k}_{n}.csv');pres=c.pres[i]
    nodes=pd.read_csv(OUT/f'vlp_{tag}_{k}_{n}.csv');nodes=nodes[nodes.issue.isna()].q.to_numpy()
    a=nodes[nodes<c.q[i]].max();b=nodes[nodes>c.q[i]].min()
    def ev(z):
        try:return S.lead(k,n,float(z),tag,pres,True)
        except (ArithmeticError,ValueError,RuntimeError):return None
    ea=ev(a);eb=ev(b);out=dict(i=int(i),ok=False)
    if ea and eb and (ea[0]==0)!=(eb[0]==0):
        for _ in range(7):
            if b-a<.03:break
            w=.5*(b-a);em=None
            for f in (0.,.2,-.2,.4,-.4,.6,-.6):
                m=.5*(a+b)+f*w;em=ev(m)
                if em:break
            if not em:break
            if (em[0]==0)==(ea[0]==0):a,ea=m,em
            else:b,eb=m,em
        u=ea if ea[0]>0 else eb
        out.update(ok=True,q=.5*(a+b),q_lo=a,q_hi=b,J=.5*(ea[3]+eb[3]),J_a=ea[3],J_b=eb[3],pwf=.5*(ea[4]+eb[4]),om=u[2],sigma_unst=u[1],n_low_q=ea[0],n_high_q=eb[0])
    (OUT/f'robust_{tag}_{k}_{n}_{i}.json').write_text(json.dumps(out,default=float))
    print('robust',tag,C.NAME[k],n,i,out['ok'],round(time.time()-t0,1),'s',flush=True);return job


def merge(wells):
    for tag,k,n in jobs_for(wells):
        f=OUT/f'fixedcrit_{tag}_{k}_{n}.csv'
        if not f.exists():continue
        c=pd.read_csv(f)
        if 'J_half' not in c:c['J_half']=np.nan
        for p in sorted(OUT.glob(f'robust_{tag}_{k}_{n}_*.json')):
            r=json.loads(p.read_text())
            if not r['ok'] or c.kind[r['i']]!='не уточнена':continue
            i=r['i'];osc=r['om']>1e-9
            c.loc[i,['kind','q','J','pwf','period_min','sigma_at','n_low_q','n_high_q','verified']]=['колебательная' if osc else 'апериодическая',r['q'],r['J'],r['pwf'],
                120*pi/r['om'] if osc else np.nan,r['sigma_unst'],r['n_low_q'],r['n_high_q'],True]
            c.loc[i,'J_half']=abs(r['J_a']-r['J_b'])/2
        c.to_csv(f,index=False)


def touch(job):
    """Касание IPR и VLP при Рпл = const: экстремум J = q/(Рпл - Рзаб(q)) вдоль VLP. В шаге 2 он уточняется minimize_scalar,
    а у оригиналов стационар есть не при каждом дебите и уточнение молча срывается. Здесь экстремум ищется перебором
    41 дебита между соседними узлами карты с пропуском дебитов без стационара. Близкие экстремумы (ближе 3 м3/сут) сливаются."""
    tag,k,n=job;t0=time.time();f=OUT/f'fixedcrit_{tag}_{k}_{n}.csv';c=pd.read_csv(f);p=pd.read_csv(OUT/f'path_{tag}_{k}_{n}.csv');new=[]
    if 'J_half' not in c:c['J_half']=np.nan
    for pres,d in p.groupby('pres'):
        d=d[d.s>0].sort_values('q');q=d.q.to_numpy();J=d.J.to_numpy();found=[]
        for i in range(1,len(q)-1):
            sign=1 if (J[i]<J[i-1] and J[i]<J[i+1]) else (-1 if (J[i]>J[i-1] and J[i]>J[i+1]) else 0)
            if not sign or q[i+1]-q[i-1]>=25:continue
            if len(c[(c.pres==pres)&c.kind.str.startswith('кас')&(c.q>=q[i-1])&(c.q<=q[i+1])]):continue
            best=(q[i],J[i])
            for z in np.linspace(q[i-1],q[i+1],41):
                try:pw=C.steady(k,n,float(z),tag)[2][0]
                except (ArithmeticError,ValueError,RuntimeError):continue
                if pres>pw and sign*z/(pres-pw)<sign*best[1]:best=(float(z),z/(pres-pw))
            found.append((sign,)+best)
        for sign in (1,-1):
            g=sorted([x for x in found if x[0]==sign],key=lambda x:x[1]);keep=[]
            for x in g:
                if keep and x[1]-keep[-1][1]<3:
                    if sign*x[2]<sign*keep[-1][2]:keep[-1]=x
                else:keep.append(x)
            for _,z,Jc in keep:
                new.append(dict(case=tag,k=k,law=C.NAME[k],N=n,pres=pres,kind='касание, мин. J' if sign>0 else 'касание, макс. J',q=z,J=Jc,pwf=pres-z/Jc,
                    period_min=np.nan,sigma_at=np.nan,n_low_q=np.nan,n_high_q=np.nan,verified=True,full=True,J_half=np.nan))
    if new:pd.concat([c,pd.DataFrame(new)],ignore_index=True).sort_values(['pres','q']).to_csv(f,index=False)
    print('touch',tag,C.NAME[k],n,'добавлено',len(new),round(time.time()-t0,1),'s',flush=True);return job


def rob(wells,nproc):
    jobs=[]
    for tag,k,n in jobs_for(wells):
        f=OUT/f'fixedcrit_{tag}_{k}_{n}.csv'
        if f.exists():
            c=pd.read_csv(f);jobs+=[(tag,k,n,int(i)) for i in c.index[c.kind=='не уточнена'] if not (OUT/f'robust_{tag}_{k}_{n}_{i}.json').exists()]
    run(robust,jobs,nproc);merge(wells)


def timerun(job):
    try:return _timerun(job)
    except Exception as exc:
        print('time FAILED',job[0],repr(exc)[:200],flush=True);return None


def _timerun(job):
    """BDF2 как в шаге 2. free=False: режимы закреплены, остановка при первой смене режима в ячейке.
    free=True: режим в каждой ячейке выбирается по карте авторов на каждом шаге, скачком."""
    key,k,n,tag,q,J,dt,hours,tol,free=job;t0=time.time();fin=OUT/f'time_{key}.npz'
    if fin.exists():return key
    x,a,o,e=C.steady(k,n,float(q),tag);lock=np.asarray(a[-4]).copy();a=S.with_pi(a,o,q,J)
    if free:a=(*a[:-4],np.full(n,-1,np.int8),*a[-3:])
    pr=a[-1];M0,F,u,flags=C.rhs(x,*a);scale=np.maximum(1.,abs(M0))*2e-11*tol;scale[::4]*=1.5e4
    y=x.copy();yp=y;M=M0;old=M0;t=0;reason='run';data=[(0.,*u[:4],0.,u[4],u[6],0,0.,0)];lu=None;nsteps=hours*3600//dt;info='';cross=0;prev=flags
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
        if obs[7]<0:
            i=np.flatnonzero(f2!=lock);reason='regime'
            info=f'ячейка {int(i[0])} из {n}, глубина {H*(1-(i[0]+.5)/n):.0f} м: {int(lock[i[0]])} -> {int(f2[i[0]])}, всего ячеек {len(i)}';break
        cross+=int(np.count_nonzero(f2!=prev));prev=f2
        if not t:lu=None
        old,M,yp,y=M,b,y,z;t+=1
        data.append((t*dt/3600,*obs[:4],obs[0]-o[0],obs[4],obs[6],it,norm,cross))
        if obs[3]<.01*q:reason='вынос < 1 %';break
        if time.time()-t0>BUDGET:reason='лимит счёта';break
    if reason=='run':reason='horizon'
    cols='hour pwf pwh qin qout delta_p minv amax iters norm cross'.split()
    np.savez_compressed(fin,values=np.array(data),columns=np.array(cols),meta=json.dumps(dict(key=key,k=k,law=C.NAME[k],N=n,case=tag,q=q,J=J,pres=pr,
        pwf0=o[0],dt=dt,hours=hours,tol=tol,free=bool(free),reason=reason,info=info,cross=cross,end=data[-1][0])))
    print('time',key,reason,round(data[-1][0],2),'h',info,round(time.time()-t0,1),'s',flush=True);return key


def op_near(k,n,tag,pres,Jt,qref):
    """Рабочая точка оригинала рядом с qref, у которой J ближе всего к Jt. У оригиналов стационар есть не при каждом
    дебите, поэтому дебит берётся из сетки, а J пересчитывается точно: J = q/(Рпл - Рзаб(q))."""
    best=None
    for q in np.linspace(.7*qref,1.5*qref,81):
        try:pw=C.steady(k,n,float(q),tag)[2][0]
        except (ArithmeticError,ValueError,RuntimeError):continue
        if pres<=pw:continue
        J=q/(pres-pw)
        if best is None or abs(J-Jt)<abs(best[1]-Jt):best=(float(q),J)
    if best is None:raise ArithmeticError('no operating point')
    return best


def time_jobs():
    jobs=[]
    for k in TLAWS:
        f=OUT/f'fixedcrit_base_{k}_800.csv'
        if not f.exists():continue
        c=pd.read_csv(f);c=c[c.kind=='колебательная']
        for pres in (200.,190.,220.):
            d=c[c.pres==pres]
            if len(d):break
        else:continue
        d=d.loc[d.q.idxmax()]
        for side,m in (('lo',.9),('hi',1.1)):
            for n in (400,800):
                try:q,Jq=op_near(k,n,'base',pres,m*d.J,d.q)
                except (ArithmeticError,ValueError,RuntimeError):continue
                kk=f'{k}_p{pres:g}_{n}_{side}'
                jobs.append((kk,k,n,'base',q,Jq,20,168,1.,False))
                jobs.append((kk+'_free',k,n,'base',q,Jq,20,168,1.,True))
                if n==800:
                    jobs.append((kk+'_dt10',k,800,'base',q,Jq,10,168,1.,False))
                    jobs.append((kk+'_tol',k,800,'base',q,Jq,20,168,.01,False))
                    jobs.append((kk+'_free_dt10',k,800,'base',q,Jq,10,168,1.,True))
    return jobs


def time_summary():
    """Сводка по всем выполненным расчётам во времени. Условия берутся из самого файла расчёта."""
    rows=[]
    for f in sorted(OUT.glob('time_*.npz')):
        key=f.stem[5:];d,m=S.tseries(key);k,n,q,J=m['k'],m['N'],m['q'],m['J']
        P=S.Point(k,n,q,m['case']);nu,sg,om=P.spectrum(1/J,True);tail=d[d.hour>=d.hour.iat[-1]-6];r=S.growth(d)
        rows.append(dict(key=key,k=k,law=C.NAME[k],N=n,q=q,J=J,pres=m['pres'],dt=m['dt'],tol=m['tol'],free=m['free'],end=m['end'],reason=m['reason'],info=m['info'],cross=m['cross'],
            sigma_lin=sg,period_lin=120*pi/om if om>1e-9 else np.nan,nunst=nu,**r,tail6=np.ptp(tail.delta_p),maxdp=float(np.abs(d.delta_p).max()),
            q_end=d.qout.iat[-1],pwf_end=d.pwf.iat[-1]))
    t=pd.DataFrame(rows).sort_values(['k','pres','free','N','J','dt','tol']).reset_index(drop=True)
    t['agree']=np.sign(t.sigma_lin)==np.sign(t.sigma_time);t.to_csv(OUT/'time.csv',index=False);return t


def run(fn,jobs,nproc):
    from concurrent.futures import ProcessPoolExecutor
    if jobs:
        with ProcessPoolExecutor(nproc) as pool:list(pool.map(fn,jobs))


def stages(wells,nproc):
    need=lambda name,jobs:[j for j in jobs if not (OUT/f'{name}_{j[0]}_{j[1]}_{j[2]}.csv').exists()]
    js=jobs_for(wells)
    run(S.analyse,need('stable',js),nproc);run(S.verify,need('verify',[j for j in js if j[2]>200]),nproc)
    run(S.fixed,need('fixedcrit',js),nproc);run(S.refine,js,nproc);run(layout,need('layout',js),nproc)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--jobs',type=int,default=4);args=ap.parse_args()
    if args.stage in ('base','all'):stages(('base',),args.jobs);print('base done',flush=True)
    if args.stage in ('rbase','all'):rob(('base',),args.jobs);print('rbase done',flush=True)
    if args.stage in ('tbase','all'):run(touch,jobs_for(('base',)),args.jobs);print('tbase done',flush=True)
    if args.stage in ('time','all'):run(timerun,time_jobs(),args.jobs);print(time_summary().to_string(),flush=True)
    if args.stage in ('other','all'):stages(('choke20','water20'),args.jobs);print('other done',flush=True)
    if args.stage in ('rother','all'):rob(('choke20','water20'),args.jobs);print('rother done',flush=True)
    if args.stage in ('tother','all'):run(touch,jobs_for(('choke20','water20')),args.jobs);print('tother done',flush=True)
    if args.stage=='tsum':print(time_summary().to_string(),flush=True)
    if args.stage in ('report','all'):
        import report2b;report2b.build()
