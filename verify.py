"""Recheck of the water20 and choke20 transients. Run next to atlas.py and regimes.py."""
import atlas as A, regimes as R
import numpy as np
from scipy.sparse.linalg import splu
from pathlib import Path
import time,json
import pandas as pd
from scipy.signal import find_peaks

OUT=Path('check')
COLS='hour pwf pwh qin qout delta_p pulse alpha_max vmin iters initial_res final_res'.split()


def run(key,kind,n,dt,hours,rt=1.,minimum=1,kick='pulse',amp=.01):
    # I and F use the four-variable formulation of step 1. S uses atlas, including Fv.
    tag,k,q={'I':('water20',5,22.),'F':('water20',14,22.),'S':('choke20',3,119.),
             'B':('choke20',3,108.58964722)}[kind]
    alg=kind in ('I','F'); stride=4 if alg else 3; imax=6 if alg else 8
    rhs,jac=(R.rhs,R.jac) if alg else (A.balance,A.matrix)
    assert 600%dt==0 and 3600%dt==0 and kick in ('pulse','mode') and minimum in (0,1)
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    x,a,o,e=R.steady(k,n,q) if alg else A.steady(tag,k,n,q)
    y=x.copy();pr=a[-1];area=np.pi*a[3]**2/4;rho0=860+140*a[2]
    if kick=='mode':
        assert not alg
        w,v=A.mode(x,a,vector=True);y+=amp*x[0]/q*(v/v[0]).real
        assert max(abs(y/x-1))<.03
    M,F,u=rhs(y,*a)[:3];scale=np.maximum(1.,abs(M))
    if alg:scale*=2e-11;scale[::4]*=1.5e4
    else:scale[::3]*=3e-7;scale[1::3]*=2e-11;scale[2::3]*=2e-11
    scale*=rt
    def store(m):return m[:-1].reshape(-1,stride)[:,1:3].sum(axis=0)*(area*A.H/n)
    inv=store(M);budget=0.;acc=prev=np.zeros(2);old=M;yp=y;lu=None
    reason='horizon';minv=u[4];flux=u[5];nlu=0;dp=0.;it=0;r0=norm=0.
    data=np.empty((hours*3600//dt+1,len(COLS)))
    for j,t in enumerate(range(0,hours*3600+1,dt)):
        data[j]=[t/3600,*u[:4],u[0]-o[0],dp,u[imax],u[4],it,r0,norm]
        if t%(24*3600)==0:
            z=data[max(0,j-21600//dt):j+1,5]
            print(key,t//3600,'h span6',np.ptp(z),'LU',nlu,'wall',round(time.perf_counter()-start,1),flush=True)
        if t==hours*3600:break
        dp=amp*np.sin(np.pi*(t+dt)/600.)**2 if kick=='pulse' and t+dt<600 else 0.
        pars=(*a[:-1],pr+dp);base=(4*M-old)/3 if t else M;h=dt*2/3 if t else dt
        z=2*y-yp;err=norm=np.inf;ok=False
        for it in range(40):
            if np.min(z)<=0 or not np.isfinite(z).all():break
            b,F,obs=rhs(z,*pars)[:3];res=b-base-h*F;norm=np.max(abs(res)/scale)
            if it==0:r0=norm
            if norm<1 and it>=minimum:ok=True;break
            if lu is None or norm>.35*err or it in (8,16,25):
                L,B=jac(z,pars);lu=splu(L-h*B);nlu+=1
            z-=lu.solve(res);err=norm
        if not ok:reason='newton';break
        if min(obs[2:5])<=0 or obs[5]>1e-8 or obs[imax]>=1 or obs[1]>=149.99:reason='outside';break
        if not t:lu=None
        liquid=(obs[2]-obs[3])*rho0/A.DAY
        net=np.array([liquid,area*(z[0]-z[-1])-liquid]);prev,acc=acc,((4*acc-prev)/3 if t else acc)+h*net
        budget=max(budget,max(abs(store(b)-inv-acc)/inv));minv=min(minv,obs[4]);flux=max(flux,obs[5])
        old,M,yp,y,u=M,b,y,z,obs
    data=data[:j+1];d=data[1:];tail=data[data[:,0]>=t/3600-6];hit=np.flatnonzero((data[:,0]>600/3600)&(abs(data[:,3]-q)>=.01*q))
    row=dict(key=key,kind=kind,N=n,dt=dt,hours=hours,rt=rt,minimum=minimum,kick=kick,amp=amp,q=q,pwf0=o[0],pres=pr,
        reason=reason,end=t/3600,first1=float(data[hit[0],0]) if len(hit) else None,span6=np.ptp(tail[:,5]),budget=budget,minv=minv,flux=flux,
        zero=int(sum(d[:,9]==0)),under=int(sum(d[:,10]<1)),worst=int(max(d[:,9],default=0)),resmax=max(d[:,11],default=0.),nlu=nlu,stationary=e)
    np.savez_compressed(OUT/(key+'.npz'),values=data,columns=COLS,x0=x,xend=y)
    (OUT/(key+'.json')).write_text(json.dumps(row,indent=2)+'\n',encoding='utf-8')
    print(key,reason,t/3600,'span6',row['span6'],'budget',budget,'minv',minv,'skips',row['zero'],flush=True)
    return row

def eigen(kind,n):
    if kind in ['I','F']:
        k=5 if kind=='I' else 14
        x,a,o,e=R.steady(k,n,22.);s=R.mode(x,a,False);w=R.mode(x,a,True) if n<=1600 else s
    else:
        q=119. if kind=='S' else 108.58964722
        x,a,o,e=A.steady('choke20',3,n,q);w=A.mode(x,a,True);s=A.mode(x,a,False)
    return dict(kind=kind,N=n,full=n<=1600,sigma=w.real,omega=abs(w.imag),period=120*np.pi/abs(w.imag),slow=s.real,pwf=o[0],pres=a[-1],stationary=e)


def series(key):
    with np.load(OUT/(key+'.npz')) as z:return pd.DataFrame(z['values'],columns=z['columns'])


def growth(row,d):
    # Only the free, small-amplitude part after the initial pulse.
    lo,hi=(12,65) if row['kind'] in ('I','F') else (6,36)
    if row['kind']=='B' or row['amp']==0 or row['end']<hi:return {}
    t=d.hour.values;p=d.delta_p.values
    ix=find_peaks(p,distance=int(.55*3600/row['dt']))[0]
    ix=ix[(t[ix]>=lo)&(t[ix]<=hi)&(p[ix]>0)]
    if len(ix)<6:return {}
    y=np.log(p[ix]);s,b=np.polyfit(t[ix],y,1)
    return dict(fit_start=lo,fit_end=hi,npeak=len(ix),slope=s,fit_T=60*np.diff(t[ix]).mean(),r2=1-np.var(y-s*t[ix])/np.var(y))


def analyze(keys):
    modes=pd.read_csv(OUT/'eigen.csv').set_index(['kind','N'])
    rows=[];cycles=[];shapes=[];windows=[]
    for key in keys:
        r=json.loads((OUT/(key+'.json')).read_text());d=series(key);n=r['N'];h=r['dt']/3600
        assert abs(d.hour.iat[-1]-r['end'])<1e-9 and np.max(abs(np.diff(d.hour)-h))<1e-9
        assert d.hour.is_monotonic_increasing and np.isfinite(d.values).all() and abs(len(d)-1-r['end']/h)<1e-7
        assert r['budget']<1e-7 and r['resmax']<1 and r['minv']>0 and r['flux']<1e-8
        assert (d.iters.iloc[1:]>=r['minimum']).all() and np.max(abs(d.pwf+d.qin-r['pres']-d.pulse))<1e-9
        m=modes.loc[(r['kind'],n)];assert abs(m.pwf-r['pwf0'])<1e-7
        w=m.sigma+1j*m.omega;wb=np.log((2+np.sqrt(1+2*h*w))/(3-2*h*w))/h
        r.update(sigma=m.sigma,Tlin=m.period,sigma_dt=wb.real,Tdt=120*np.pi/wb.imag,qmin=d.qin.min(),qmax=d.qin.max(),
                 qoutmin=d.qout.min(),qoutmax=d.qout.max(),maxalpha=d.alpha_max.max(),**growth(r,d))
        size=21600//r['dt']
        for j in range(size,len(d),size):
            sel=d.delta_p.values[j-size:j+1];windows.append(dict(key=key,end_h=d.hour.iat[j],span=np.ptp(sel),low=min(sel),high=max(sel)))
        c,waves=A.cycles(d);r.update(cycles=len(c),repeat=False,ok40=False)
        if len(c):cycles.append(c.assign(key=key))
        if len(c)>=20:
            b=c.iloc[-20:];z=b.iloc[-1];span=b.span.mean();T=b.period_min.mean()
            r.update(last_end=z.end,last_cycle=z.span,last_T=z.period_min,last20=span,T20=T,mean20=b.mean_p.mean(),pmin20=b.pmin.mean(),pmax20=b.pmax.mean(),
                     span_rel=z.span_rel,T_rel=z.period_rel,mean_rel=z.mean_rel,shape_rel=z.wave_rel)
            if r['reason']=='horizon' and z.ok20==1 and r['end']-z.end<1.5*T/60:
                i=np.flatnonzero(c.ok20.fillna(0).to_numpy()!=1)[-1]+1
                r.update(repeat=True,from_h=c.start.iat[i-19],confirmed=c.end.iat[i])
                shapes.append(pd.DataFrame(dict(key=key,phase=np.arange(256)/256,pwf=waves[-20:].mean(axis=0))))
                if len(c)>=40:
                    b=c.iloc[-40:];v=waves[-40:];a=b.span.mean()
                    score=max(np.ptp(b.span)/a,np.ptp(b.period_min)/b.period_min.mean(),np.ptp(b.mean_p)/a,
                              np.sqrt(np.mean((v-v.mean(axis=0))**2,axis=1)).max()/a)
                    r.update(score40=score,ok40=bool(a>=.02 and score<=.01))
        rows.append(r)
    for name,items in [('cycles',cycles),('waves',shapes)]:
        if items:pd.concat(items,ignore_index=True).to_csv(OUT/(name+'.csv'),index=False)
    pd.DataFrame(windows).to_csv(OUT/'spans.csv',index=False)
    tab=pd.DataFrame(rows);tab.to_csv(OUT/'runs.csv',index=False);return tab


# key, law, cell count, seconds, hours, tolerance multiplier, minimum corrections, excitation, magnitude
JOBS=[('I32','I',3200,20,336),('I16','I',1600,20,480),('I16t','I',1600,20,480,.01),('I16d','I',1600,10,432),
      ('I8','I',800,20,768),('Sp8','S',800,20,168),('Sp4','S',400,20,168),
      ('Sp2','S',200,20,168),('Sp2t','S',200,20,168,.01),('Sp2d','S',200,10,168),
      ('Sm2','S',200,20,144,1.,1,'mode'),('Bp2','B',200,20,72),('I4','I',400,20,336),
      ('F16','F',1600,20,336),('F16o','F',1600,20,336,1.,0),('F8','F',800,20,168),
      ('F8d','F',800,10,168),('F8t','F',800,20,168,.01),('I16q','I',1600,20,168,1.,1,'pulse',0.),
      ('Sp2q','S',200,20,144,1.,1,'pulse',0.)]


def pairs(tab):
    z=tab.set_index('key');rows=[]
    waves=pd.read_csv(OUT/'waves.csv').pivot(index='phase',columns='key',values='pwf') if tab.repeat.any() else {}
    for key,other in [('Sp2','Sm2'),('Sp2','Sp2t'),('Sp2','Sp2d'),('Sp2','Sp4'),('Sp2','Sp8'),
                      ('I16','I16t'),('I16','I16d'),('I16','I8')]:
        if not all(k in z.index and z.at[k,'repeat'] for k in (key,other)):continue
        a=z.loc[key];b=z.loc[other];err=waves[other]-waves[key]
        rows.append(dict(ref=key,other=other,delta_span=b.last20-a.last20,delta_period=b.T20-a.T20,
                         span_change_pct=100*(b.last20/a.last20-1),period_change_pct=100*(b.T20/a.T20-1),
                         bias_atm=err.mean(),rms_atm=np.sqrt(np.mean(err**2))))
    pd.DataFrame(rows).to_csv(OUT/'pairs.csv',index=False)



def column(y,a):
    k,r,f,D=a[:4];n=len(y)//4;lines=[]
    for i in range(n):
        p,z,jg,G=y[4*i+1:4*i+5];T=363.15-60*(i+.5)/n
        alpha,L,Q,s,ml,mu,rs,b,bg=A.flash(p,z,T,f);jl=(G-jg*Q)/L
        c,v,_=R.relation(k,alpha,jg,jl,L,Q,s,ml,D);vg=c*(jg+jl)+v
        lines.append(((n-i-.5)*A.H/n,p,alpha,jl/(1-alpha),vg,jl*A.DAY*np.pi*D**2/(4*b)))
    return pd.DataFrame(lines,columns='depth p alpha vl vg q_liq'.split())


def probe(key,step):
    # Re-start from the last admissible state; BE once, BDF2 afterwards. Reject the first nonpositive flow.
    r=json.loads((OUT/(key+'.json')).read_text());assert r['kind']=='I' and r['reason']=='outside'
    y=np.load(OUT/(key+'.npz'))['xend'];n=r['N'];a=(*A.inputs('water20',5),np.full(n,-1,np.int8),r['pres'])
    M,F,u,_=R.rhs(y,*a);scale=np.maximum(1.,abs(M))*2e-11;scale[::4]*=1.5e4
    old=M;yp=y;lu=None;out=[]
    for j in range(1,1+int(2*r['dt']/step)):
        h=step if j==1 else step*2/3;base=M if j==1 else (4*M-old)/3
        z=2*y-yp;err=np.inf
        for it in range(30):
            assert np.min(z)>0
            b,F,o,_=R.rhs(z,*a);res=b-base-h*F;norm=np.max(abs(res)/scale)
            if it and norm<1:break
            if lu is None or norm>.35*err or it in (8,16,25):
                L,B=R.jac(z,a);lu=splu(L-h*B)
            z-=lu.solve(res);err=norm
        else:raise ArithmeticError('boundary restart')
        assert o[2]>0 and o[5]<1e-8 and o[6]<1 and o[1]<149.99
        if min(o[3:5])<=0:
            for state,sig,dt,ok in [(y,u,(j-1)*step,1),(z,o,j*step,0)]:
                c=column(state,a);v=c.iloc[-1]
                assert abs(v.q_liq-sig[3])<1e-7 and abs(min(c.vl.min(),c.vg.min())-sig[4])<1e-8
                out.append(dict(key=key,step_s=step,accepted=ok,offset_s=dt,hour=r['end']+dt/3600,depth=c.depth[c.vl.idxmin()],
                                qin=sig[2],qout=sig[3],vmin=sig[4],liquid_top=v.vl,gas_top=v.vg,alpha=v.alpha,pwf=sig[0]))
            return out
        if j==1:lu=None
        old,M,yp,y,u=M,b,y,z,o
    raise ArithmeticError('no contact in the restart window')


def diagnostics(z):
    # Never append the nonphysical trial to the accepted history.
    contact=[];profiles=[];reg=[]
    for r in z.itertuples():
        if r.reason=='outside' and r.kind=='I':
            a=(*A.inputs('water20',5),np.full(r.N,-1,np.int8),r.pres)
            y=np.load(OUT/(r.key+'.npz'))['xend'];profiles.append(column(y,a).assign(key=r.key))
            for step in (1.,.25):contact.extend(probe(r.key,step))
    if profiles:
        pd.concat(profiles).to_csv(OUT/'profiles.csv',index=False)
        pd.DataFrame(contact).to_csv(OUT/'contact.csv',index=False)
    if (OUT/'previous.npz').is_file():
        with np.load(OUT/'previous.npz') as base:
            for key in base.files:
                if key not in set(z.key):continue
                x=base[key];y=series(key)[['hour','pwf','delta_p']].values;n=min(len(x),len(y))
                err=np.max(abs(x[:n]-y[:n]),axis=0);assert err[0]<1e-6
                reg.append(dict(key=key,points=n,end_h=y[n-1,0],max_pressure_error=err[1],max_delta_error=err[2]))
        pd.DataFrame(reg).to_csv(OUT/'regression.csv',index=False)


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import argparse
    p=argparse.ArgumentParser();p.add_argument('task',choices=['all','compute','audit','render','csv'])
    p.add_argument('--jobs',type=int,default=4);args=p.parse_args();OUT.mkdir(exist_ok=True)
    if args.task in ('all','compute'):
        with ProcessPoolExecutor(args.jobs) as pool:
            futures=[pool.submit(run,*job) for job in JOBS]
            for f in futures:f.result()
        z=[eigen(*v) for v in sorted(set(j[1:3] for j in JOBS))]
        pd.DataFrame(z).to_csv(OUT/'eigen.csv',index=False)
    if args.task=='csv':
        for key,*_ in JOBS:series(key).to_csv(OUT/(key+'.csv'),index=False,float_format='%.17g')
    else:
        z=analyze([j[0] for j in JOBS]);pairs(z);diagnostics(z)
        print(z[['key','end','reason','sigma','slope','span6','repeat','last20','T20','ok40']].to_string(index=False))
        assert (((z.reason=='horizon')&(z.end==z.hours)) | ((z.kind=='I')&(z.reason=='outside'))).all(), 'Check failed runs'
        if args.task in ('all','render'):
            from solver_check.plots import draw
            draw(OUT,series)
