"""Шаг 4, разбор отказов при допуске Ньютона x0,01: невязка по итерациям на отказавшем подшаге и её чувствительность к возмущению состояния на 1e-15.
Запуск из корня репозитория: python step4_backflow/diag/tolfloor.py (нужны data/fail_<ключ>_tol.npz трёх остановленных расчётов)."""
import sys,numpy as np
sys.path.insert(0,'step4_backflow');import back as B
C,S=B.C,B.S
rng=np.random.default_rng(1)
for tag,q in (('base',12),('gor75',10),('gor50',6)):
    j=B.job(tag,q,tol=.01,hours=360);key,k,n,_,q,J,dt,hours,tol,snap,eres=j
    x,a,o,e=C.steady(k,n,float(q),tag);a=S.with_pi(a,o,q,J);pr=a[-1];args=(*a[:7],a[8],a[9])
    M0,F,u=B.rhs(x,*args,pr,eres);scale=np.maximum(1.,abs(M0))*2e-11*tol;scale[::4]*=1.5e4
    c=np.load(B.OUT/f'fail_{key}.npz');y=c['y'];M=c['M'];pars=(*args,pr,eres)
    st=B.Stepper(scale);zz=y;bb=M;ns=64;h=dt/ns
    for s in range(ns):
        z0=zz.copy();ok,z1,b1,obs,it,norm=st.solve(z0,bb,h,pars)
        if not ok:break
        zz,bb=z1,b1
    # повтор отказавшего подшага с записью невязки по итерациям
    z=zz.copy();hist=[];lu=None
    for it in range(40):
        b,F,obs=B.rhs(z,*pars);res=b-bb-h*F;nr=np.max(abs(res)/scale);hist.append(nr)
        L,Bm=B.jac(z,pars);lu=B.splu((L-h*Bm).tocsc());z=z-lu.solve(res)
    b,F,obs=B.rhs(z,*pars);res=b-bb-h*F;i=int(np.argmax(abs(res)/scale))
    noise=[]
    for r in range(20):
        zp=z*(1+1e-15*rng.standard_normal(len(z)));b2,F2,_=B.rhs(zp,*pars);noise.append(np.max(abs(b2-bb-h*F2)/scale))
    print(key,'подшаг',s,'из 64; невязка в долях допуска по итерациям (якобиан на каждой):',' '.join(f'{v:.3g}' for v in hist[:6]),'...',' '.join(f'{v:.3g}' for v in hist[-6:]))
    print('   наибольшая невязка: уравнение',i%4,'ячейка',i//4,'из',n,'; при возмущении состояния на 1e-15 отн.: min',f'{min(noise):.3g}','max',f'{max(noise):.3g}','; то же при обычном допуске (x0.01):',f'{min(noise)/100:.3g}',f'{max(noise)/100:.3g}',flush=True)
