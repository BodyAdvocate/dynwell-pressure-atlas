"""Шаг 4. Обратный ток жидкости: правые части с выбором донора жидкости по знаку её потока.

Запуск из корня репозитория:
    python step4_backflow/back.py check --jobs 4     # 4.1: сравнение со старой схемой там, где обратного тока нет
    python step4_backflow/back.py pointc --jobs 4    # 4.2: точка C базы (S-ref, q0 = 18, PI = 1) дальше 132 ч
    python step4_backflow/back.py stopped --jobs 4   # 4.4: расчёты листа S-ref, остановленные прежней схемой (--only ключи через запятую)
Остальные стадии и порядок запуска: RUN.md.
Код atlas.py, compare.py и шагов 2, 2b, 3 не меняется, только импортируется.

Что изменено относительно compare.rhs (только численная схема и границы, формула дрейфа та же):
  1. Грань над ячейкой i. Скорости фаз берутся из замыкания в ячейке i, как и раньше: v_g = C0*j + v_d,
     v_l = (j - a_i*v_g)/(1 - a_i). Поток газа a_i*v_g (донор снизу). Поток жидкости: если v_l >= 0, донор снизу (как раньше);
     если v_l < 0, донор сверху: j_l = s*exp(-eres/s)*v_l, где s = 1 - a_{i+1} доля жидкости в верхней ячейке;
     плотность и растворённый газ тоже из ячейки i+1. При s много больше eres это (s - eres)*v_l: eres играет роль остаточной
     плёнки, которая вниз почти не стекает. Это численная регуляризация, чтобы ячейка не высыхала до a = 1.
     Переключение донора сглажено на ширине DELTA по потоку массы жидкости (утечка вверх не больше DELTA).
  2. Устье. Жидкость снаружи не заходит: если замыкание в верхней ячейке требует v_l < 0, поток жидкости через устье равен нулю,
     выходит только газ: F = j_g - min(a*v_g, G/rho_g).
  3. Забой. При отрицательном притоке (Рзаб выше Рпл) в пласт уходит смесь состава нижней ячейки; IPR та же линейная.
  4. Трение считается по фактическому объёмному потоку на грани.
Где v_l >= 0 во всех ячейках, приток положителен и на устье выходит жидкость, арифметика совпадает с compare.rhs.
Не описано: течение газа вниз (расчёт останавливается с пометкой), вход газа через штуцер снаружи.
Замыкания: только Shi (коды 30...35), формула допускает встречное течение. Остальные не проверялись.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import sys,json,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'step2_critical_pi'),str(ROOT/'step3_vlp_families')]
import numpy as np,pandas as pd
from math import pi,sqrt
from numba import njit
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
import pi as S,compare as C,atlas as A
from atlas import H,DAY,ATM,flash,choke,friction,g,plus
from math import exp
from compare import coeff,bottom,inflow_pressure

OUT=HERE/'data';ERES=1e-3;BUDGET=1e9
DELTA=1e-4   # кг/(м2 с): ширина сглаживания переключения донора жидкости (номинальный поток массы десятки кг/(м2 с))
WTOP=1e-6    # м/с: ширина сглаживания условия на устье
COLS='hour pwf pwh qin qout nback amax jgmin liquid gasout zback iters sub'.split()


@njit(cache=True)
def rhs(x,k,r,f,D,d,lo,w,J,pb,pr,eres):
    n=len(x)//4;dx=H/n;area=pi*D**2/4;rho0=860+140*f;feed=rho0+A.rg*r*(1-f)
    st=np.empty((n,9))
    for i in range(n):
        a,L,R,s,ml,m,rs,b,bg=flash(x[4*i+1],x[4*i+2],363.15-60*(i+.5)/n,f)
        st[i,0]=a;st[i,1]=L;st[i,2]=R;st[i,3]=s;st[i,4]=ml;st[i,5]=m;st[i,6]=rs;st[i,7]=b;st[i,8]=bg
    M=x.copy();F=np.empty_like(x);lp=lr=lj=lm=0.;err=amax=liq=0.;jgmin=1e9;nback=0;zback=-1.
    m1=rho0/(st[0,7]+(1-f)*(x[2]-st[0,6])*st[0,8]);m2=m1*A.rg*x[2]*(1-f)/rho0
    if x[0]>=0:prev=x[0]*rho0/feed;rate=x[0]*area*DAY/feed
    else:prev=x[0]*m1/(m1+m2);rate=prev*area*DAY/rho0
    pw=inflow_pressure(rate,pr,J,pb)
    fg=fl=fc=G=p=rho=jf=m=L=0.
    for i in range(n):
        h=4*i;p=x[h+1];z=x[h+2];jg=x[h+3];G=x[h+4]
        a=st[i,0];L=st[i,1];R=st[i,2];s=st[i,3];ml=st[i,4];m=st[i,5];rs=st[i,6];b=st[i,7];bg=st[i,8];rho=(1-a)*L+a*R
        fg=jg*R;fl=G-fg
        if fl>=DELTA or i==n-1:
            jl=fl/L;jf=jl+jg;fc=fl*rho0/(rho0+A.rg*rs*(1-f))
        else:
            up=plus(fl,DELTA);dn=fl-up;sl=max(1-st[i+1,0],1e-300);L2=st[i+1,1]
            if eres>0:av=max(sl*exp(-eres/sl),1e-30)       # исходный вариант плёнки (шаг 4)
            else:av=sl*sl/(sl-eres)                        # вариант 'rat' (шаг 5): eres < 0 означает s*s/(s + |eres|)
            jl=up/L+dn/L2*(1-a)/av;jf=up/L+dn/L2+jg
            fc=up*rho0/(rho0+A.rg*rs*(1-f))+dn*rho0/(rho0+A.rg*st[i+1,6]*(1-f))
            if fl<0:
                nback+=1
                if zback<0:zback=(i+1)*dx
        j=jl+jg
        c,v,_=coeff(k,a,jg,jl,L,R,s,ml,D,lo,w,-1,0.)
        vg=c*j+v;amax=max(amax,a);jgmin=min(jgmin,jg)
        M[h+1]=rho0/(b+(1-f)*(z-rs)*bg);M[h+2]=M[h+1]*A.rg*z*(1-f)/rho0;M[h+3]=0.;liq+=M[h+1]
        F[h+1]=(prev-fc)/dx;F[h+2]=(x[h]-G)/dx-F[h+1]
        if i==n-1:
            A1=a*vg;B1=G/R
            if B1-A1>=WTOP:F[h+3]=jg-A1
            elif B1-A1<=-WTOP:F[h+3]=jg-B1
            else:F[h+3]=jg-(B1-plus(B1-A1,WTOP))
            if fl<0:fl=0.;fc=0.;fg=G;jf=jg;nback+=1
        else:F[h+3]=jg-a*vg
        err=max(err,abs(F[h+3]))
        if i==0:
            j0=bottom(k,x[0],a,L,R,s,ml,D,lo,w) if x[0]>0 else x[0]/rho
            F[0]=2*(pw-p)*ATM/dx-rho*g-friction(j0,rho,m,D)+(G-x[0])/dx
        else:
            rm=.5*(rho+lr)
            F[h]=(lp-p)*ATM/dx-rm*g-friction(lj,rm,lm,D)+.5*(x[h-4]-2*x[h]+G)/dx
        prev,lp,lr,lj,lm=fc,p,rho,jf,m
    eps=1.e-5*(G+.001);a1=fg+sqrt(fg*fg+eps*eps);a2=fl+sqrt(fl*fl+eps*eps)
    ph=choke(G,a1/(a1+a2),L,D,d)
    F[-1]=2*(p-ph)*ATM/dx-rho*g-friction(jf,rho,m,D)+(x[-5]-G)/dx
    return M,F,np.array([pw,ph,rate,fc*area*DAY/rho0,float(nback),amax,jgmin,liq*dx*area/rho0,(G-fc)*area*DAY/A.rg,zback,err])


def jac(x,args,eps=2e-7):
    n=len(x);h=eps*np.maximum(1.,abs(x))
    off=np.arange(-6,7)[:,None];ij=off+np.arange(n)
    use=(ij>=0)&(ij<n);blocks=np.empty((2,13,n))
    for b in range(13):
        j=np.arange(b,n,13);u=x.copy();v=x.copy();u[j]+=h[j];v[j]-=h[j]
        a=rhs(u,*args);z=rhs(v,*args);idx=np.clip(off+j,0,n-1)
        for i in range(2):blocks[i][:,j]=(a[i]-z[i])[idx]/(2*h[j])
    return [csc_matrix((v[use],(ij[use],np.broadcast_to(np.arange(n),ij.shape)[use])),shape=(n,n)) for v in blocks]


class Stepper:
    """Неявный шаг: Ньютон с конечно-разностным якобианом, поправка на каждом шаге обязательна."""
    def __init__(self,scale):self.scale=scale;self.lu=None;self.msg=''
    def solve(self,z,base,h,pars):
        err=np.inf;self.msg=''   # сообщение относится только к этому вызову
        for it in range(40):
            if min(z[1::4].min(),z[2::4].min())<=0 or not np.isfinite(z).all():return False,z,None,None,it,err
            try:
                b,F,obs=rhs(z,*pars);res=b-base-h*F;norm=np.max(abs(res)/self.scale)
                if not np.isfinite(norm):self.msg='невязка не число';return False,z,None,None,it,err
                if it and norm<1:return True,z,b,obs,it,norm
                if self.lu is None or norm>.35*err or it in (8,16,25):
                    L,B=jac(z,pars);Am=(L-h*B).tocsc()
                    if not np.isfinite(Am.data).all():self.msg='якобиан не число';self.lu=None;return False,z,None,None,it,err   # иначе SuperLU падает с ошибкой сегментации
                    rmax=np.zeros(Am.shape[0]);np.maximum.at(rmax,Am.indices,abs(Am.data))
                    if rmax.min()==0:self.msg='в якобиане нулевая строка';return False,z,None,None,it,err   # на такой матрице SuperLU портит память (сообщения DGEMV/DTRSV, иногда ошибка сегментации); шаг считается несошедшимся, как при 'Factor is exactly singular'
                    self.lu=splu(Am)
            except (ValueError,ArithmeticError,RuntimeError) as e:
                self.msg=repr(e)[:80];return False,z,None,None,it,err
            zn=z-self.lu.solve(res);zn[1::4]=np.maximum(zn[1::4],.2*z[1::4]);zn[2::4]=np.maximum(zn[2::4],.2*z[2::4]);z=zn;err=norm   # давление и запас газа не уходят ниже 0,2 прежнего за итерацию
        return False,z,None,None,40,err


def timerun(job):
    """BDF2 с постоянным шагом dt. Если Ньютон не сошёлся, шаг повторяется восемью неявными шагами Эйлера по dt/8, затем 64 по dt/64.
    Состояние сохраняется каждые 60 с счёта в ck_<key>.npz, повторный запуск продолжает с этого места."""
    key,k,n,tag,q,J,dt,hours,tol,snap,eres=job;t0=time.time();fin=OUT/f'prof_{key}.npz';ck=OUT/f'ck_{key}.npz'
    if fin.exists():return key
    x,a,o,e=C.steady(k,n,float(q),tag);a=S.with_pi(a,o,q,J);pr=a[-1];args=(*a[:7],a[8],a[9])   # k,r,f,D,d,lo,w,J,pb
    M0,F,u=rhs(x,*args,pr,eres);scale=np.maximum(1.,abs(M0))*2e-11*tol;scale[::4]*=1.5e4;st=Stepper(scale)
    nsteps=int(hours*3600//dt);every=max(1,int(snap//dt))
    if ck.exists():
        c=np.load(ck,allow_pickle=True);y=c['y'];yp=c['yp'];M=c['M'];old=c['old'];t=int(c['t']);data=[tuple(r) for r in c['data']];snaps=[(float(h),s) for h,s in zip(c['sh'],c['sx'])]
    else:
        y=x.copy();yp=y;M=M0;old=M0;t=0;data=[(0.,u[0],u[1],u[2],u[3],u[4],u[5],u[6],u[7],u[8],u[9],0,0)];snaps=[(0.,x.copy())]
    reason='run';last=time.time()
    while t<nsteps and reason=='run':
        tt=t*dt;dp=.01*np.sin(pi*(tt+dt)/600.)**2 if tt+dt<600 else 0.
        pars=(*args,pr+dp,eres);base=(4*M-old)/3 if t else M;h=dt*2/3 if t else dt
        z0=2*y-yp;z0[1::4]=np.maximum(z0[1::4],.2*y[1::4]);z0[2::4]=np.maximum(z0[2::4],.2*y[2::4])
        ok,z,b,obs,it,norm=st.solve(z0,base,h,pars);sub=0
        if not ok:
            for ns in (8,64):      # дробление шага: 8 шагов Эйлера по dt/8, если не помогло, 64 по dt/64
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
        data.append((t*dt/3600,*obs[:10],it,sub))
        if t%every==0:snaps.append((t*dt/3600,y.copy()))
        if time.time()-last>60:
            np.savez(ck,y=y,yp=yp,M=M,old=old,t=t,data=np.array(data),sh=np.array([s[0] for s in snaps]),sx=np.array([s[1] for s in snaps]));last=time.time()
        if time.time()-t0>BUDGET:reason='лимит счёта';break
    if reason=='run':reason='horizon'
    if snaps[-1][0]<data[-1][0]:snaps.append((data[-1][0],y.copy()))
    np.savez_compressed(fin,values=np.array(data),columns=np.array(COLS),hours=np.array([s[0] for s in snaps]),states=np.array([s[1] for s in snaps]),
        meta=json.dumps(dict(key=key,k=k,law=C.NAME[k],N=n,case=tag,q=q,J=J,pres=pr,pwf0=o[0],dt=dt,hours=hours,tol=tol,snap=snap,eres=eres,reason=reason,end=data[-1][0],args=[float(v) for v in args])))
    np.savez(OUT/f'rst_{key}.npz',y=y,yp=yp,M=M,old=old,t=t)   # состояние для продолжения (стадия fine)
    if ck.exists():ck.unlink()
    print('back',key,reason,round(data[-1][0],2),'h',round(time.time()-t0,1),'s',flush=True);return key


def load(key):
    z=np.load(OUT/f'prof_{key}.npz');return pd.DataFrame(z['values'],columns=z['columns']),json.loads(str(z['meta'])),z['hours'],z['states']


@njit(cache=True)
def fields(x,k,r,f,D,d,lo,w,J,pb,pr,eres):
    """По состоянию: давление, доля жидкости, приведённые скорости жидкости и газа на верхней грани каждой ячейки, м/с."""
    n=len(x)//4;out=np.empty((4,n));st=np.empty((n,3))
    for i in range(n):
        a,L,R,s,ml,m,rs,b,bg=flash(x[4*i+1],x[4*i+2],363.15-60*(i+.5)/n,f);st[i,0]=a;st[i,1]=L;st[i,2]=R
    for i in range(n):
        h=4*i;jg=x[h+3];fl=x[h+4]-jg*st[i,2]
        if i==n-1 and fl<0:fl=0.
        out[0,i]=x[h+1];out[1,i]=1-st[i,0];out[2,i]=fl/(st[i,1] if fl>=0 or i==n-1 else st[i+1,1]);out[3,i]=jg
    return out


def run(fn,jobs,nproc):
    from concurrent.futures import ProcessPoolExecutor
    if jobs:
        with ProcessPoolExecutor(nproc) as pool:list(pool.map(fn,jobs))


# ---------- 4.1: сравнение со старой схемой ----------

def check_jobs():
    # те же точки, что в листе S-ref шага 3: B базы (затухает) и пульсации на штуцере 20 мм; обратного тока там нет
    return [('chk_base_q21_400',30,400,'base',21.,1.,20,168,1.,3600,ERES),('chk_choke20_q120_400',30,400,'choke20',120.,1.,20,168,1.,3600,ERES),
            ('chk_base_q18_400_cut',30,400,'base',18.,1.,20,120,1.,3600,ERES)]


def check_summary():
    import vlp as V
    rows=[]
    for key,k,n,tag,q,J,dt,hours,tol,snap,eres in check_jobs():
        d,m,hh,X=load(key);old=np.load(HERE.parent/'step3_vlp_families'/'data'/f'single_{k}'/f'prof_{tag}_q{q:g}_{n}.npz')
        o=pd.DataFrame(old['values'],columns=old['columns']);N=min(len(d),len(o));d=d.iloc[:N];o=o.iloc[:N]
        x,a,oo,e=C.steady(k,n,float(q),tag);a=S.with_pi(a,oo,q,J);M1,F1,u1,_=C.rhs(x,*a);M2,F2,u2=rhs(x,*a[:7],a[8],a[9],a[10],eres)
        rows.append(dict(key=key,case=tag,q=q,N=n,hours=d.hour.iat[-1],steps=N-1,rhs_M=float(np.max(abs(M1-M2))),rhs_F=float(np.max(abs(F1-F2))),
            d_pwf=float(np.max(abs(d.pwf-o.pwf))),d_pwh=float(np.max(abs(d.pwh-o.pwh))),d_qin=float(np.max(abs(d.qin-o.qin))),d_qout=float(np.max(abs(d.qout-o.qout))),
            nback_max=int(d.nback.max()),sub=int(d['sub'].sum()),reason=m['reason'],old_reason=json.loads(str(old['meta']))['reason']))
    t=pd.DataFrame(rows);t.to_csv(OUT/'check.csv',index=False);return t


# ---------- 4.2, 4.3: точка C базы и её проверки ----------

def job(tag,q,n=400,dt=20,hours=720,tol=1.,eres=ERES,k=30,J=1.,snap=3600,name=''):
    # eres < 0: вариант плёнки 'rat' с тем же по модулю параметром, в ключе помечается _rat (при |eres| = ERES) или _rat<значение>
    key=f'{tag}_q{q:g}_{n}'+(f'_dt{dt}' if dt!=20 else '')+('' if tol==1 else '_tol' if tol==.01 else f'_tol{tol:g}')+(('_rat' if eres==-ERES else f'_rat{-eres:g}') if eres<0 else (f'_e{eres:g}' if eres!=ERES else ''))+name
    return (key,k,n,tag,float(q),J,dt,hours,tol,snap,eres)


def stopped_jobs(extra=240.,floor=360.):
    """4.4: расчёты листа S-ref (шаг 3), остановленные прежней схемой. Горизонт: время прежней остановки + extra, но не меньше floor часов."""
    U=pd.read_csv(ROOT/'step3_vlp_families'/'data'/'single_30_unstable.csv');U=U[(U.kind=='stop')&(U.N==400)].copy()
    order=['base','choke20','choke14','choke8','gor50','gor75','water20','water40','tubing50.3','tubing76','tubing100.3'];U['o']=[order.index(c) for c in U.case]
    return [job(r.case,r.q,hours=float(np.ceil(max(floor,r.end+extra)/24)*24)) for r in U.sort_values(['o','q']).itertuples() if not (r.case=='base' and r.q==18)]


def spec_jobs(spec):
    """Произвольный список расчётов: 'скважина:q:ячеек:шаг:допуск:плёнка:часы;...' Плёнка exp или rat. Часы 0: как в стадии stopped."""
    hrs={(j[3],j[4]):j[7] for j in stopped_jobs()};hrs[('base',18.)]=720.;out=[]
    for item in spec.split(';'):
        if not item.strip():continue
        tag,q,n,dt,tol,film,hours=item.strip().split(':');q=float(q);hours=float(hours) or hrs.get((tag,q),360.)
        out.append(job(tag,q,int(n),int(dt),hours,float(tol),ERES if film=='exp' else -ERES))
    return out


STAGES={'retry':lambda:retry_jobs(),'stopped':stopped_jobs,'pointc':lambda:[job('base',18)],'redo':lambda:[job('base',18,eres=1e-4),job('base',18,800)],
        'pointc_checks':lambda:[job('base',18,200),job('base',18,800),job('base',18,dt=10),job('base',18,tol=.01),job('base',18,eres=1e-4),job('base',18,eres=1e-2)]}


def retry_jobs():
    """Расчёты, остановленные отказом Ньютона: вернуть сохранённое состояние перед отказом и продолжить (после добавления дробления dt/64)."""
    out=[]
    for f in sorted(OUT.glob('prof_*.npz')):
        z=np.load(f);m=json.loads(str(z['meta']));ff=OUT/f"fail_{m['key']}.npz"
        if not m['reason'].startswith('newton') or not ff.exists():continue
        c=np.load(ff);np.savez(OUT/f"ck_{m['key']}.npz",y=c['y'],yp=c['yp'],M=c['M'],old=c['old'],t=int(c['t']),data=z['values'],sh=z['hours'],sx=z['states'])
        f.unlink();ff.unlink();out.append((m['key'],m['k'],m['N'],m['case'],m['q'],m['J'],m['dt'],m['hours'],m['tol'],m['snap'],m['eres']))
    return out


def fine(src='base_q18_400',more=4.,snap=120):
    """Продолжение расчёта src из сохранённого состояния rst_<src>.npz ещё на more часов со снимками профиля каждые snap секунд."""
    r=np.load(OUT/f'rst_{src}.npz');t=int(r['t']);key=src+'_fine';ck=OUT/f'ck_{key}.npz';fin=OUT/f'prof_{key}.npz'
    tag,q,n=src.split('_')[0],float(src.split('_')[1][1:]),int(src.split('_')[2]);dt=20
    if not fin.exists() and not ck.exists():
        np.savez(ck,y=r['y'],yp=r['yp'],M=r['M'],old=r['old'],t=t,data=np.zeros((1,len(COLS)))+np.array([t*dt/3600]+[0.]*(len(COLS)-1)),sh=np.array([t*dt/3600]),sx=np.array([r['y']]))
    return timerun((key,30,n,tag,q,1.,dt,t*dt/3600+more,1.,snap,ERES))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--only',default='',help='ключи расчётов через запятую');ap.add_argument('--spec',default='',help='для стадии spec: скважина:q:ячеек:шаг:допуск:плёнка:часы;...');args=ap.parse_args();OUT.mkdir(exist_ok=True)
    if args.stage=='check':
        run(timerun,check_jobs(),args.jobs);print(check_summary().to_string())
    if args.stage=='csum':print(check_summary().to_string())
    if args.stage=='fine':fine()
    if args.stage=='test':     # пробный расчёт для новой машины: точка B базы, должен совпасть с эталоном шага 3 бит в бит
        j=check_jobs()[0];timerun(j);d,m,_,_=load(j[0]);o=np.load(ROOT/'step3_vlp_families'/'data'/'single_30'/'prof_base_q21_400.npz');o=pd.DataFrame(o['values'],columns=o['columns'])
        dif=max(float(np.max(abs(d[c].to_numpy()-o[c].to_numpy()))) for c in ('pwf','pwh','qin','qout'));print('TEST',j[0],'шагов',len(d)-1,'наибольшая разница с эталоном',dif,'СОВПАЛО БИТ В БИТ' if dif==0 else 'НЕ СОВПАЛО')
    if args.stage=='spec':
        jb=spec_jobs(args.spec);print('расчётов:',len(jb),[j[0] for j in jb],flush=True);run(timerun,jb,args.jobs)
    if args.stage in STAGES:
        only=[k for k in args.only.split(',') if k];jb=[j for j in STAGES[args.stage]() if not only or j[0] in only]
        print('расчётов:',len(jb),flush=True);run(timerun,jb,args.jobs)
