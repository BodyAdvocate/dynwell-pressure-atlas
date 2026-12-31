"""Шаг 5: сводка, рисунки, отчёт. Запуск из корня: python step5_choke_ramp/report5.py [map|sum|time|build|all]
Порядок полной сборки: report5.py sum, concl5.py (выводы по таблицам), report5.py all."""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ramp as R
D=HERE/'data';F=HERE/'figures';F.mkdir(exist_ok=True)
COL={188.88:'#3b4cc0',190.:'#111111',192.:'#2a9d8f',195.:'#e07b39',200.:'#b5179e'}
COND='S-ref (Shi и др., 2005), база: ГФ 100 м³/м³, вода 0 %, НКТ 62 мм, глубина 2500 м; PI = 1 ст. м³/(сут·атм)'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25})

def segs(ax,x,y,stable,color,lw=2.2):
    """Сплошная линия там, где точка устойчива, пунктир там, где нет."""
    x=np.asarray(x);y=np.asarray(y);s=np.asarray(stable)
    for i in range(len(x)-1):
        ok=s[i] and s[i+1];ax.plot(x[i:i+2],y[i:i+2],color=color,lw=lw if ok else 1.3,ls='-' if ok else (0,(4,2)),solid_capstyle='round')

def fig_map(n=400):
    m=pd.read_csv(D/f'map_30_{n}.csv');c=pd.read_csv(D/'crit_30.csv');fig,ax=plt.subplots(1,3,figsize=(16,5.6))
    for P,g in m.groupby('pres'):
        up=g[g.s_static<1].sort_values('d');lo=g[g.s_static>=1].sort_values('d');col=COL[P]
        for a,col_y in zip(ax[:2],('q','pwf')):
            segs(a,up.d,up[col_y],up.nunst==0,col)
            if len(lo):a.plot(lo.d,lo[col_y],color=col,lw=1,ls=':')
            a.text(up.d.iat[-1]+.2,up[col_y].iat[-1],f'{P:g}',color=col,va='center',fontweight='bold')
        cc=c[(c.pres==P)&(c.N==n)]
        if len(cc) and np.isfinite(cc.d_crit.iat[0]):
            for a,col_y in zip(ax[:2],('q','pwf')):a.plot(cc.d_crit,cc[col_y],'v',color=col,ms=9,mec='k',mew=.6,zorder=5)
        ax[2].plot(up.d,up.sigma,color=col,lw=1.8,marker='o',ms=3);ax[2].text(up.d.iat[-1]+.2,up.sigma.iat[-1],f'{P:g}',color=col,va='center',fontweight='bold')
    ax[0].set_ylabel('Дебит жидкости в рабочей точке, ст. м³/сут');ax[1].set_ylabel('Забойное давление в рабочей точке, атм');ax[2].set_ylabel('Ведущее собственное число, 1/ч (ниже нуля: устойчива)');ax[2].axhline(0,color='k',lw=.8);ax[2].set_ylim(-1.5,14)
    for a in ax:a.set_xlabel('Диаметр штуцера, мм');a.set_xlim(4.5,21.8)
    ax[0].set_title('Дебит',loc='left',fontweight='bold');ax[1].set_title('Забойное давление',loc='left',fontweight='bold');ax[2].set_title('Устойчивость верхней точки',loc='left',fontweight='bold')
    h=[plt.Line2D([],[],color='gray',lw=2.2,label='верхняя рабочая точка устойчива'),plt.Line2D([],[],color='gray',lw=1.3,ls=(0,(4,2)),label='верхняя рабочая точка неустойчива (растущие колебания)'),
       plt.Line2D([],[],color='gray',lw=1,ls=':',label='нижняя рабочая точка (всегда неустойчива, граница «работает / глохнет»)'),plt.Line2D([],[],color='gray',marker='v',ls='',ms=9,mec='k',label='критический диаметр (смена знака)')]
    fig.legend(handles=h,loc='lower center',ncol=2,frameon=False,fontsize=9.5)
    fig.suptitle('Рабочие точки при постоянном пластовом давлении в зависимости от открытия штуцера (цифры у кривых: Рпл, атм)\n'+COND+f'\nСтационар и полный спектр, сетка {n} ячеек; линия за штуцером 10 атм',fontsize=10.5)
    fig.tight_layout(rect=(0,.11,1,.9));fig.savefig(F/'map.png',dpi=140);plt.close(fig)

def series(key):
    """Ряд опыта: готовый расчёт или сохранённое состояние незаконченного."""
    f=D/f'prof_{key}.npz'
    if f.exists():
        z=np.load(f);return pd.DataFrame(z['values'],columns=z['columns']),json.loads(str(z['meta'])),True
    c=np.load(D/f'ck_{key}.npz',allow_pickle=True);return pd.DataFrame(c['data'],columns=R.COLS),None,False

def branch(pres,n=400):
    m=pd.read_csv(D/f'map_30_{n}.csv');g=m[(m.pres==pres)&(m.s_static<1)].sort_values('d');lo=m[(m.pres==pres)&(m.s_static>=1)].sort_values('d');return g,lo

def envelope(d,win=3.):
    """Наименьшее и наибольшее Рзаб в скользящем окне win часов (окно длиннее периода пульсаций)."""
    k=max(3,int(win*3600/((d.hour.iat[1]-d.hour.iat[0])*3600)));r=d.pwf.rolling(k,center=True,min_periods=k//2);return r.min(),r.max()

TITLE={'open_step_9_12_9':'Открытие скачком 9 → 12 мм и возврат к 9 мм','open_ramp_9_12_9':'Плавное открытие 9 → 12 мм и плавный возврат (0,015 мм/ч)','open_step_9_14_9':'Открытие скачком 9 → 14 мм и возврат к 9 мм',
       'close_step_9_5_9':'Закрытие скачком 9 → 5 мм и возврат к 9 мм','close_ramp_9_5_9':'Плавное закрытие 9 → 5 мм и плавный возврат (0,02 мм/ч)','open_step_9_12_10':'Открытие скачком 9 → 12 мм и возврат к 10 мм',
       'open_step_9_12_9.5':'Открытие скачком 9 → 12 мм и возврат к 9,5 мм','close_step_9_4_9':'Закрытие скачком 9 → 4 мм и возврат к 9 мм','open_q_9_12_9':'Скачком 9 → 12 мм, через 36 ч возврат к 9 мм','open_q_9_12_10':'Скачком 9 → 12 мм, через 36 ч возврат к 10 мм','open_q_9_12_9.5':'Скачком 9 → 12 мм, через 36 ч возврат к 9,5 мм','open_q_9_12_8':'Скачком 9 → 12 мм, через 36 ч возврат к 8 мм','open_q_9_12_9.75':'Скачком 9 → 12 мм, через 36 ч возврат к 9,75 мм','open_q_9_12_9.25':'Скачком 9 → 12 мм, через 36 ч возврат к 9,25 мм','open_q_9_12_9.9':'Скачком 9 → 12 мм, через 36 ч возврат к 9,9 мм','open_q_9_12_9.85':'Скачком 9 → 12 мм, через 36 ч возврат к 9,85 мм','open_q_9_12_9.8':'Скачком 9 → 12 мм, через 36 ч возврат к 9,8 мм','open_q_9_12_9.95':'Скачком 9 → 12 мм, через 36 ч возврат к 9,95 мм','open_q_9_12_10_800':'Скачком 9 → 12 мм, через 36 ч возврат к 10 мм; 800 ячеек','open_q_9_12_10_dt10':'Скачком 9 → 12 мм, через 36 ч возврат к 10 мм; шаг 10 с','open_q_9_12_9.75_800':'Скачком 9 → 12 мм, через 36 ч возврат к 9,75 мм; 800 ячеек',**{f'close_tau{t:g}':f'Закрытие 9 → 5 мм линейно за {lab}' for t,lab in ((.1,'6 мин'),(.5,'30 мин'),(2,'2 ч'),(3,'3 ч'),(4,'4 ч'),(6,'6 ч'),(20,'20 ч'),(60,'60 ч'))},**{f'close_tau{t}_{v}':f'Закрытие 9 → 5 мм линейно за {t} ч; {vl}' for t in (2,6) for v,vl in (('800','800 ячеек'),('dt10','шаг 10 с'))},'close_step_9_5.5_800':'Закрытие скачком 9 → 5,5 мм; 800 ячеек','close_step_9_5_800':'Закрытие скачком 9 → 5 мм; 800 ячеек','close_step_9_7':'Закрытие скачком 9 → 7 мм','close_step_9_6':'Закрытие скачком 9 → 6 мм','close_step_9_5.5':'Закрытие скачком 9 → 5,5 мм','const_10':'Постоянно 10 мм, старт со стационара с малым возмущением','open_step_9_10':'Скачком 9 → 10 мм','const_9.75':'Постоянно 9,75 мм, старт со стационара с малым возмущением'}

def cycles(d,ncyc=20,skip=0):
    """Последние ncyc полных циклов по максимумам Рзаб (как в шаге 4): период, размах, среднее и их разброс."""
    from scipy.signal import find_peaks
    t=d.hour.to_numpy();y=d.pwf.to_numpy()
    if np.ptp(y)<1e-3:return None
    pk=find_peaks(y,prominence=.25*np.ptp(y[len(y)//2:]))[0];pk=pk[(pk>0)&(pk<len(y)-1)]
    if skip:pk=pk[:-skip]
    if len(pk)<ncyc+1:return None
    pk=pk[-ncyc-1:];den=y[pk-1]-2*y[pk]+y[pk+1];off=np.where(abs(den)>1e-14,.5*(y[pk-1]-y[pk+1])/np.where(abs(den)>1e-14,den,1.),0.)
    tp=t[pk]+off*(t[1]-t[0]);per=np.diff(tp)*60;amp=np.array([np.ptp(y[a:b+1]) for a,b in zip(pk,pk[1:])]);mean=np.array([y[a:b].mean() for a,b in zip(pk,pk[1:])])
    return dict(i0=int(pk[0]),i1=int(pk[-1]),period=float(per.mean()),amp=float(amp.mean()),mean=float(mean.mean()),period_spread=float(np.ptp(per)/per.mean()),amp_spread=float(np.ptp(amp)/amp.mean()),mean_spread=float(np.ptp(mean)/amp.mean()))

def holds(spec,end):
    """Участки с постоянным диаметром: (начало, конец, диаметр), часы."""
    T,Dm=R.sched(spec);out=[]
    for i in range(len(T)):
        t1=T[i+1] if i+1<len(T) else end
        if i+1<len(T) and Dm[i+1]!=Dm[i]:continue
        if t1-T[i]>1 and T[i]<end:out.append((T[i],min(t1,end),Dm[i]))
    return out

def summary(pres=190.):
    import exps
    up,lo=branch(pres);rows=[]
    for key,e in exps.EXPS.items():
        if not ((D/f'prof_{key}.npz').exists() or (D/f'ck_{key}.npz').exists()):continue
        d,m,done=series(key);end=d.hour.iat[-1]
        for a,b,dm in holds(e['spec'],end):
            w=d[(d.hour>=a)&(d.hour<=b)].reset_index(drop=True);tail=w[w.hour>=b-12];c=cycles(w);c2=cycles(w,20,20);qs=float(np.interp(dm,up.d,up.q,left=np.nan));ps=float(np.interp(dm,up.d,up.pwf,left=np.nan))
            r=dict(key=key,done=done,t0=a,t1=b,full=bool(b>=(a+1) and (done or b<end-1e-9)),d=dm,q_steady=qs,pwf_steady=ps,stable_lin=bool(np.interp(dm,up.d,(up.nunst==0).astype(float),left=np.nan)==1) if np.isfinite(qs) else None)
            if np.ptp(tail.pwf)<2e-3:
                kind='dead' if abs(tail.qin.iat[-1])<.01 and abs(tail.pwf.iat[-1]-pres)<.01 else 'steady'
            else:kind='cycle' if c and max(c['period_spread'],c['amp_spread'],c['mean_spread'])<.01 else 'unsettled'
            ww=w.iloc[c['i0']:c['i1']+1] if c else tail;p5,p95=np.percentile(ww.pwf,[5,95])
            r.update(kind=kind,pwf_end=float(w.pwf.iat[-1]),qin_end=float(w.qin.iat[-1]),p5=p5,p95=p95,period=c['period'] if c else np.nan,amp=c['amp'] if c else np.nan,
                spread=max(c['period_spread'],c['amp_spread'],c['mean_spread']) if c else np.nan,drift=max(abs(c['period']-c2['period'])/c['period'],abs(c['amp']-c2['amp'])/c['amp'],abs(c['mean']-c2['mean'])/c['amp']) if c and c2 else np.nan,
                qin_mean=float(ww.qin.mean()),qout_max=float(ww.qout.max()),noflow=float((ww.qout<.01*max(qs,1) if np.isfinite(qs) else ww.qout<.1).mean()),back_share=float((ww.nback>0).mean()),sub_share=float((w['sub']>0).mean()),range_last12=float(np.ptp(tail.pwf)))
            rows.append(r)
    T=pd.DataFrame(rows);T.to_csv(D/'summary.csv',index=False);return T


def fig_time(keys,name,pres=190.):
    up,lo=branch(pres);fig,ax=plt.subplots(3,len(keys),figsize=(max(12.5,7.2*len(keys)),8.6),sharex='col',squeeze=False,gridspec_kw=dict(height_ratios=(1,2.4,2.2)))
    for j,key in enumerate(keys):
        d,m,done=series(key);t=d.hour
        ax[0,j].plot(t,d.d,color='k',lw=1.6);ax[0,j].axhline(float(pd.read_csv(D/'crit_30.csv').query('N==400 and pres==@pres').d_crit.iat[0]),color='#c1121f',lw=.9,ls='--')
        ax[0,j].set_title(TITLE.get(key,key)+('' if done else f'\n(расчёт не закончен: {t.iat[-1]:.0f} ч)'),loc='left',fontweight='bold',fontsize=10.5)
        ax[1,j].plot(t,d.pwf,color='#3b4cc0',lw=.7);ax[1,j].plot(t,np.interp(d.d,up.d,up.pwf,left=np.nan),color='k',lw=1,ls='--');ax[1,j].axhline(pres,color='gray',lw=.8,ls=':')
        ax[2,j].plot(t,d.qout,color='#e07b39',lw=.6,label='вынос жидкости на устье');ax[2,j].plot(t,d.qin,color='#2a9d8f',lw=.9,label='приток на забое');ax[2,j].plot(t,np.interp(d.d,up.d,up.q,left=np.nan),color='k',lw=1,ls='--',label='стационар при текущем диаметре')
        ax[2,j].set_xlabel('Время, ч');ax[2,j].set_ylim(-3,1.22*max(40,min(90,d.qout.quantile(.999)*1.05)))
    ax[0,0].set_ylabel('Штуцер, мм');ax[1,0].set_ylabel('Забойное давление, атм');ax[2,0].set_ylabel('Дебит жидкости, ст. м³/сут');ax[2,0].legend(frameon=False,fontsize=8.5,loc='upper left',ncol=3)
    fig.suptitle('Изменение открытия штуцера во времени, Рпл = %g атм постоянно\n'%pres+COND+'\nСхема с обратным током (шаг 4), сетка 400 ячеек, шаг 20 с, скачок штуцера за 1 мин; старт со стационара при начальном диаметре\nКрасный пунктир: критический диаметр по спектру. Чёрный пунктир: стационар при текущем диаметре. Серый пунктир: Рпл',fontsize=10.5)
    fig.tight_layout(rect=(0,0,1,.89));fig.savefig(F/f'{name}.png',dpi=130);plt.close(fig)

def fig_hyst(key='open_ramp_9_12_9',pres=190.):
    d,m,done=series(key);up,lo=branch(pres);lo_,hi_=envelope(d);dc=float(pd.read_csv(D/'crit_30.csv').query('N==400 and pres==@pres').d_crit.iat[0])
    i=int(np.argmax(d.d.values));fig,ax=plt.subplots(1,2,figsize=(13,5.4))
    for a,(sl,col,lab) in zip((0,0),((slice(0,i),'#c1121f','открытие'),(slice(i,None),'#3b4cc0','закрытие'))):
        ax[0].fill_between(d.d.values[sl],lo_.values[sl],hi_.values[sl],color=col,alpha=.35,lw=0,label=f'{lab}: Рзаб от наименьшего до наибольшего за 3 ч')
        ax[1].plot(d.d.values[sl],(hi_-lo_).values[sl],color=col,lw=1.6,label=lab)
    segs(ax[0],up.d,up.pwf,up.nunst==0,'k');ax[0].set_xlim(8.8,12.2);ax[1].set_xlim(8.8,12.2);ax[0].set_ylim(155,185)
    for a in ax:a.axvline(dc,color='gray',lw=.9,ls='--');a.set_xlabel('Диаметр штуцера, мм')
    ax[0].set_ylabel('Забойное давление, атм');ax[1].set_ylabel('Размах Рзаб за 3 ч, атм');ax[1].set_yscale('log');ax[1].set_ylim(1e-4,40)
    ax[0].legend(frameon=False,fontsize=9,loc='lower left');ax[1].legend(frameon=False,fontsize=9,loc='lower right');ax[1].text(.02,.03,'размах около 0,06 атм до начала колебаний: медленный дрейф стационара за 3 ч',transform=ax[1].transAxes,fontsize=8)
    ax[0].set_title('Рзаб при плавном открытии и закрытии',loc='left',fontweight='bold');ax[1].set_title('Размах колебаний (логарифмическая шкала)',loc='left',fontweight='bold')
    fig.suptitle('Гистерезис по открытию штуцера: плавно 9 → 12 → 9 мм со скоростью 0,015 мм/ч, Рпл = %g атм\n'%pres+COND+'\nСетка 400 ячеек, шаг 20 с. Чёрная линия: стационар (сплошная устойчив, пунктир неустойчив); серый пунктир: критический диаметр %.2f мм по спектру'%dc+('' if done else f'. Расчёт не закончен: {d.hour.iat[-1]:.0f} ч'),fontsize=10.5)
    fig.tight_layout(rect=(0,0,1,.88));fig.savefig(F/'hysteresis.png',dpi=130);plt.close(fig)


TAUS=(('close_step_9_5_9',1/60.,'1 мин'),('close_tau0.1',.1,'6 мин'),('close_tau0.5',.5,'30 мин'),('close_tau2',2.,'2 ч'),('close_tau3',3.,'3 ч'),('close_tau4',4.,'4 ч'),('close_tau6',6.,'6 ч'),('close_tau20',20.,'20 ч'),('close_tau60',60.,'60 ч'),('close_ramp_9_5_9',200.,'200 ч'))
CHK5=(('close_tau2_800',2.,5.),('close_tau2_dt10',2.,5.),('close_tau6_800',6.,5.),('close_tau6_dt10',6.,5.),('close_step_9_5.5_800',1/60.,5.5),('close_step_9_5_800',1/60.,5.))
DEPTH=(('close_step_9_7',7.),('close_step_9_6',6.),('close_step_9_5.5',5.5),('close_step_9_5_9',5.),('close_step_9_4_9',4.))
def have_run(k):return (D/f'prof_{k}.npz').exists() or (D/f'ck_{k}.npz').exists()

def closing(pres=190.):
    """5.4: исход закрытия в зависимости от времени закрытия (до 5 мм) и от глубины скачка. Оценка по участку при конечном диаметре до следующего изменения штуцера."""
    import exps
    up,lo=branch(pres);rows=[]
    for fam,items in (('tau',[(k,t,5.) for k,t,_ in TAUS]),('depth',[(k,1/60.,dm) for k,dm in DEPTH]),('check',list(CHK5))):
        for key,tau,dm in items:
            if not have_run(key):continue
            d,m,done=series(key);T,Dm=R.sched(exps.EXPS[key]['spec']);i=int(np.argmax(np.isclose(Dm,dm)));j=i
            while j+1<len(T) and np.isclose(Dm[j+1],dm):j+=1
            t0=T[i];t1=T[j] if j+1<len(T) else d.hour.iat[-1]
            t1=min(t1,d.hour.iat[-1]);w=d[(d.hour>=24)&(d.hour<=t1)];tail=w[w.hour>=t1-12];qs=float(np.interp(dm,up.d,up.q,left=np.nan));ql=float(np.interp(dm,lo.d,lo.q,left=np.nan,right=np.nan)) if len(lo) else np.nan
            kind='dead' if abs(tail.qin.iat[-1])<.01 and abs(tail.pwf.iat[-1]-pres)<.01 else 'steady' if np.ptp(tail.pwf)<2e-3 else 'unsettled'
            rows.append(dict(family=fam,key=key,done=done,tau_h=tau,d=dm,q_steady=qs,q_lower=ql,hold_h=float(t1-t0),kind=kind,pwf_end=float(tail.pwf.iat[-1]),qin_end=float(tail.qin.iat[-1]),qin_min=float(w.qin.min()),pwf_max=float(w.pwf.max()),
                             t_noflow=float((w.qout<.01).sum()*(d.hour.iat[1]-d.hour.iat[0])),back_steps=int((w.nback>0).sum()),sub_steps=int((w['sub']>0).sum())))
    C5=pd.DataFrame(rows);C5.to_csv(D/'closing.csv',index=False);return C5

def fig_closing(pres=190.):
    up,lo=branch(pres);fig,ax=plt.subplots(2,2,figsize=(14.5,9.2));cm=plt.get_cmap('viridis')
    ks=[(k,t,lab) for k,t,lab in TAUS if have_run(k)]
    for j,(key,tau,lab) in enumerate(ks):
        d,m,done=series(key);w=d[(d.hour>=23)&(d.hour<=24+max(tau,0)+110)];col=cm(j/max(1,len(ks)-1)*.92)
        if key=='close_step_9_5_9':w=w[w.hour<=134]
        ax[0,0].plot(w.hour-24,w.pwf,color=col,lw=1.3,label=lab);ax[0,1].plot(w.hour-24,w.qin,color=col,lw=1.3,label=lab)
    ds=[(k,dm) for k,dm in DEPTH if have_run(k)]
    for j,(key,dm) in enumerate(ds):
        d,m,done=series(key);w=d[(d.hour>=23)&(d.hour<=84)];col=cm(j/max(1,len(ds)-1)*.92)
        ax[1,0].plot(w.hour-24,w.pwf,color=col,lw=1.3,label=f'{dm:g} мм'.replace('.',','));ax[1,1].plot(w.hour-24,w.qin,color=col,lw=1.3,label=f'{dm:g} мм'.replace('.',','))
    for a in ax[:,0]:a.axhline(pres,color='gray',lw=.8,ls=':');a.set_ylabel('Забойное давление, атм')
    for a in ax[:,1]:a.axhline(0,color='gray',lw=.8,ls=':');a.set_ylabel('Приток на забое, ст. м³/сут')
    q5=float(up[up.d==5].q.iat[0]);p5=float(up[up.d==5].pwf.iat[0]);ql=float(lo[lo.d==5].q.iat[0]);pl=float(lo[lo.d==5].pwf.iat[0])
    ax[0,0].axhline(p5,color='k',lw=.8,ls='--');ax[0,0].axhline(pl,color='#c1121f',lw=.8,ls='--');ax[0,1].axhline(q5,color='k',lw=.8,ls='--');ax[0,1].axhline(ql,color='#c1121f',lw=.8,ls='--')
    ax[0,0].set_xlim(-1,172);ax[0,1].set_xlim(-1,172);ax[1,0].set_xlim(-1,60);ax[1,1].set_xlim(-1,60)
    for a in ax.ravel():a.set_xlabel('Время от начала закрытия, ч')
    ax[0,0].set_title('Закрытие 9 → 5 мм за разное время: Рзаб',loc='left',fontweight='bold');ax[0,1].set_title('То же: приток',loc='left',fontweight='bold')
    ax[1,0].set_title('Закрытие скачком (за 1 мин) с 9 мм до разного диаметра: Рзаб',loc='left',fontweight='bold');ax[1,1].set_title('То же: приток',loc='left',fontweight='bold')
    ax[0,1].legend(title='время закрытия',frameon=False,fontsize=8.5,ncol=5,loc='upper right');ax[1,1].legend(title='конечный диаметр',frameon=False,fontsize=8.5,ncol=5,loc='upper right')
    ax[0,1].set_ylim(-1,24.5);ax[1,1].set_ylim(-1,24.5)
    fig.suptitle('Закрытие штуцера: выживает ли фонтан в зависимости от времени и глубины закрытия, Рпл = %g атм\n'%pres+COND+'\nСетка 400 ячеек, шаг 20 с, старт со стационара при 9 мм. Серый пунктир: Рпл и нулевой приток\nВерхний ряд: чёрный пунктир это устойчивая рабочая точка при 5 мм, красный пунктир это нижняя (неустойчивая) рабочая точка при 5 мм',fontsize=10.5)
    fig.tight_layout(rect=(0,0,1,.89));fig.savefig(F/'closing.png',dpi=130);plt.close(fig)


KIND={'steady':'стационар','dead':'фонтан прекратился','cycle':'установившиеся пульсации','unsettled':'колебания не установились'}
def num(x,nd=2):
    if x is None or (isinstance(x,float) and not np.isfinite(x)):return 'нет'
    return f'{x:.{nd}f}'.replace('.',',')
def table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'---|'*len(head)]+['| '+' | '.join(str(c) for c in r)+' |' for r in rows])+'\n'

def build(pres=190.):
    import re,subprocess,exps
    m=pd.read_csv(D/'map_30_400.csv');c=pd.read_csv(D/'crit_30.csv');chk=pd.read_csv(D/'check.csv');T=summary(pres);up,lo=branch(pres)
    t=['# Шаг 5. Изменение открытия штуцера во времени и гистерезис\n',
       'Модель: '+COND+', IPR линейная, давление в линии за штуцером 10 атм. Замыкание одно: S-ref. Пластовое давление в каждом опыте постоянно, рабочая точка смещается вдоль IPR сама. '
       'Расчёт во времени: схема с обратным током жидкости шага 4 (`step4_backflow/back.py`), неявный BDF2, шаг 20 с, сетка 400 ячеек, если не сказано иное. Всё ниже относится к этой численной модели, а не к реальной скважине.\n',
       '## 5.1 Рабочие точки и устойчивость в зависимости от диаметра штуцера\n',
       'Для каждого диаметра и пластового давления найдены все пересечения VLP с прямой IPR (дебит от 2 до 200 ст. м³/сут) и посчитан полный спектр линеаризованной задачи при PI = 1. '
       'Критический диаметр: смена знака ведущего собственного числа верхней рабочей точки (уточнение делением отрезка до 0,002 мм).\n','{{fig:map|Рабочие точки при постоянном пластовом давлении в зависимости от диаметра штуцера}}\n']
    rows=[]
    for P in sorted(c.pres.unique()):
        g=c[c.pres==P].set_index('N');u=m[(m.pres==P)&(m.s_static<1)].sort_values('d');l=m[(m.pres==P)&(m.s_static>=1)]
        rows.append([num(P),*[num(g.d_crit.get(n,np.nan)) if n in g.index else 'не считалось' for n in (200,400,800)],num(g.q.get(400,np.nan),1),num(g.pwf.get(400,np.nan),1),num(g.period_min.get(400,np.nan),0),
                     num(u.q.iat[-1],1),num(u.d.iat[0],1),f'{num(l.q.min(),1)}…{num(l.q.max(),1)}' if len(l) else 'нет'])
    t+=[table(['Рпл, атм','Критический диаметр, мм: 200 ячеек','400 ячеек','800 ячеек','Дебит на границе, м³/сут (400)','Рзаб на границе, атм','Период на границе, мин','Дебит при 20 мм, м³/сут','Наименьший диаметр с рабочей точкой на сетке 5…20 мм','Дебит нижней рабочей точки, м³/сут'],rows),
        'Шире критического диаметра верхняя рабочая точка неустойчива (пара комплексных собственных чисел с положительной вещественной частью). Нижняя рабочая точка неустойчива во всех посчитанных случаях '
        f'(от {int(m[m.s_static>=1].nunst.min())} до {int(m[m.s_static>=1].nunst.max())} растущих мод). При 186 атм рабочих точек нет ни при одном диаметре от 5 до 20 мм.\n',
        f'Рабочие точки при Рпл = {num(pres,0)} атм (сетка 400 ячеек):\n']
    rows=[[num(r.d,1),num(r.q,2),num(r.pwf,2),num(r.pwh,2),num(r.sigma,3),num(r.period_min,0),'да' if r.nunst==0 else 'нет',num(float(lo[lo.d==r.d].q.iat[0]),2) if (lo.d==r.d).any() else 'нет'] for r in up.itertuples() if r.d in (5,6,7,8,9,9.5,10,10.5,11,12,14,16,20)]
    t+=[table(['Штуцер, мм','Дебит, м³/сут','Рзаб, атм','Руст, атм','Ведущее собственное число, 1/ч','Период ведущей моды, мин','Устойчива','Дебит нижней точки, м³/сут'],rows),
        '## 5.2 Расчёт во времени с законом d(t) и проверка совпадения с шагом 4\n',
        '`ramp.py` повторяет `back.timerun`, но диаметр штуцера на каждом шаге берётся из кусочно-линейного закона d(t) в конце шага. «Скачок» выполняется линейно за 1 мин (3 шага). '
        'При постоянном диаметре 10 мм расчёт сравнён с расчётами шага 4 (точка B базы без обратного тока и точка C с обратным током):\n',
        table(['Расчёт','Расчёт шага 4','Длина, ч','Шагов','Шагов с обратным током','Наибольшая разница Рзаб, атм','Руст, атм','Приток, м³/сут','Вынос, м³/сут','Поле состояния'],
              [[r.key,r.old,num(r.hours,0),int(r.steps),int(r.nback_steps),repr(r.d_pwf),repr(r.d_pwh),repr(r.d_qin),repr(r.d_qout),repr(r.d_state)] for r in chk.itertuples()]),
        '## 5.3 Опыты\n',f'Все опыты начинаются со стационара при 9 мм (Рпл = {num(pres,0)} атм, дебит {num(float(up[up.d==9].q.iat[0]),2)} м³/сут, Рзаб {num(float(up[up.d==9].pwf.iat[0]),2)} атм). '
        'В таблице каждый участок с постоянным диаметром оценён по своему концу: «стационар» и «фонтан прекратился», если за последние 12 ч Рзаб меняется меньше чем на 0,002 атм; '
        '«установившиеся пульсации», если 20 последних циклов совпадают по периоду, размаху и среднему в пределах 1 %. P5…P95 по 20 последним циклам. Начальный участок 0…24 ч при 9 мм (стационар) в таблице не показан.\n']
    rows=[]
    for r in T.itertuples():
        if r.t0<1 and (T.key==r.key).sum()>1:continue   # начальный участок при 9 мм у всех опытов одинаков: стационар
        cyc=r.kind in ('cycle','unsettled')
        rows.append([TITLE.get(r.key,r.key)+('' if r.done else ' (расчёт не закончен)'),f'{num(r.t0,0)}…{num(r.t1,0)}'+('' if r.full else ' (участок не закончен)'),num(r.d,1),num(r.q_steady,2),('да' if r.stable_lin else 'нет') if r.stable_lin is not None and r.stable_lin==r.stable_lin else 'точки нет',
            KIND[r.kind],f'{num(r.p5,1)}…{num(r.p95,1)}' if cyc else num(r.pwf_end,2),num(r.period,1) if cyc else 'нет',num(r.qin_mean,2) if cyc else num(r.qin_end,2),num(r.noflow,2) if cyc else 'нет',num(100*r.spread,2) if cyc else 'нет',num(100*r.sub_share,1)])
    t+=[table(['Опыт','Участок, ч','Штуцер, мм','Дебит стационара, м³/сут','Стационар устойчив по спектру','Исход на участке','Рзаб: P5…P95 или конечное, атм','Период, мин','Приток: средний за цикл или конечный, м³/сут','Доля цикла без выноса жидкости','Разброс 20 циклов, %','Шагов с дроблением, %'],rows)]
    C5=closing(pres);lab={k:l for k,_,l in TAUS};lab.update({k:f'{t:g} ч' for k,t,dm in CHK5 if t>.02})
    if len(C5):
        t+=['## 5.4 Скорость и глубина закрытия\n','Закрытие с 9 мм: линейно до 5 мм за разное время и скачком (за 1 мин) до разного диаметра. Исход оценён по концу участка с конечным диаметром. '
            '«Наименьший приток» и «наибольшее Рзаб» взяты за всё время от начала закрытия до конца участка. В конце таблицы проверки по обе стороны порога на 800 ячейках и с шагом 10 с (рабочие точки для справки взяты с сетки 400).\n',
            table(['Опыт','Время закрытия','Конечный диаметр, мм','Устойчивая рабочая точка, м³/сут','Нижняя (неустойчивая) точка, м³/сут','Участок при конечном диаметре, ч','Исход','Рзаб в конце, атм','Приток в конце, м³/сут','Наименьший приток, м³/сут','Наибольшее Рзаб, атм','Время без выноса жидкости, ч','Шагов с обратным током'],
              [[TITLE.get(r.key,r.key)+('' if r.done else ' (расчёт не закончен)'),lab.get(r.key,'1 мин'),num(r.d,1),num(r.q_steady,2),num(r.q_lower,2),num(r.hold_h,0),KIND[r.kind],num(r.pwf_end,2),num(r.qin_end,3),num(r.qin_min,3),num(r.pwf_max,2),num(r.t_noflow,1),int(r.back_steps)] for r in C5.itertuples()]),
            '{{fig:closing|Закрытие штуцера: исход в зависимости от времени и глубины закрытия}}\n']
    have=lambda n:(F/f'{n}.png').exists()
    for n,cap in (('time_open','Открытие штуцера за границу устойчивости и возврат: скачком и плавно'),('hysteresis','Плавное открытие и закрытие: Рзаб и размах колебаний в зависимости от диаметра'),('time_back2','Возврат после пульсаций к 9 и 8 мм'),('time_back','Возврат после пульсаций к 10 и 9,75 мм'),('time_back3','Возврат после пульсаций к 9,8 и 9,5 мм'),('time_close','Закрытие до 5 мм и возврат: скачком и плавно'),('time_far','Открытие до 14 мм; закрытие ниже касания'),('time_ctrl','Контроль при 10 мм: старт с покоя и скачок 9 → 10 мм')):
        if have(n):t.append('{{fig:%s|%s}}\n'%(n,cap))
    text='\n'.join(t)+'\n'+(HERE/'conclusions.md').read_text(encoding='utf8')
    rep=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda mm:f'![{mm[2]}](figures/{mm[1]}.png)\n\n*{mm[2]}*',text)
    git=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda mm:f'*Рисунок «{mm[2]}»: `figures/{mm[1]}.png` в архиве и в PDF.*',text)
    (HERE/'report.md').write_text(rep,encoding='utf8');(HERE/'README.md').write_text(git,encoding='utf8')
    (HERE/'style.css').write_text('body{font-family:"DejaVu Sans",sans-serif;font-size:8.5pt;line-height:1.35}table{border-collapse:collapse;font-size:7pt;margin:6pt 0}td,th{border:.4pt solid #999;padding:1.5pt 3pt}img{max-width:100%;max-height:158mm;display:block;margin:0 auto}table{width:100%}h2{page-break-after:avoid}p{orphans:3}code{font-size:7.5pt}h1{font-size:15pt}h2{font-size:12pt}h3{font-size:10pt}@page{size:A4 landscape;margin:12mm}')
    subprocess.run(['pandoc','report.md','-f','gfm','-t','html','-s','--metadata','title=DynWell. Шаг 5. Штуцер во времени и гистерезис','-c','style.css','-o','report.html'],cwd=HERE,check=True)
    from weasyprint import HTML
    HTML(str(HERE/'report.html')).write_pdf(str(HERE/'DynWell_Step5_Choke_Ramp.pdf'));print('step5 ok')


if __name__=='__main__':
    what=sys.argv[1] if len(sys.argv)>1 else 'all'
    if what in ('map','all'):fig_map()
    if what in ('sum','all'):
        pd.set_option('display.width',250);print(summary().round(3).to_string());closing()
    if what in ('time','all'):
        have=lambda k:(D/f'prof_{k}.npz').exists() or (D/f'ck_{k}.npz').exists()
        for name,keys in (('time_open',['open_step_9_12_9','open_ramp_9_12_9']),('time_close',['close_step_9_5_9','close_ramp_9_5_9']),('time_back',['open_q_9_12_10','open_q_9_12_9.75']),('time_back3',['open_q_9_12_9.8','open_q_9_12_9.5']),('time_back2',['open_q_9_12_9','open_q_9_12_8']),('time_far',['open_step_9_14_9','close_step_9_4_9']),('time_ctrl',['const_10','open_step_9_10'])):
            keys=[k for k in keys if have(k)]
            if keys:fig_time(keys,name)
        if have('open_ramp_9_12_9'):fig_hyst()
        if have('close_tau0.1'):fig_closing()
    if what in ('build','all'):build()
