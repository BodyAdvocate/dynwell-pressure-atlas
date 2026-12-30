"""Шаг 3, дополнение. Разброс VLP и границ устойчивости по гладким замыканиям.

Запуск из корня репозитория:
    python step3_vlp_families/vlp.py map --jobs 4 --laws 30,1,6,5,31,3 --mesh 200     # карты, около 15 минут на 4 ядрах
    python step3_vlp_families/vlp.py map --jobs 4 --laws 30,1 --mesh 400                # проверка сетки (по желанию)
    python step3_vlp_families/spread.py --jobs 4                                        # сводка, рисунки, SPREAD.md, PDF
Код vlp.py, report3.py и шагов 2, 2b не меняется, только импортируется. Прежние файлы в data не перезаписываются:
новые карты имеют в имени код замыкания (30, 1, 31, 5, 6, 3), сводки называются spread_*.
Для base, choke20 и water20 карты всех семи замыканий берутся готовыми из step2_critical_pi/data.
"""
import json,re,subprocess,argparse
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import vlp as V
import report3 as R
import compare as C,atlas as A
from report import num,table,cond

HERE=Path(__file__).resolve().parent;D=HERE/'data';FIG=HERE/'figures'
LAWS=(70,30,31,1,5,6,3)                 # BG14, S-ref, S-WG, Nicklin (оригиналы), I*, HK*, Atlas (адаптации)
ADAPT=(5,6,3);N0=200
LC={70:'#111111',30:'#1f77b4',31:'#6baed6',1:'#2ca02c',5:'#e08a1e',6:'#9467bd',3:'#d62728'}
QT={'q_none':'Левее неустойчиво при любом J','q_J1':'Граница устойчивости при J = 1','q_min':'Минимум VLP'}
def name(k):return C.NAME[k]
def short(t):return cond(t).split(', глубина')[0]


def bounds(tag,k,n):
    """Главные границы по дебиту для одного набора, замыкания и сетки. Главная граница: первая слева.
    Остальные смены (вторые зоны) считаются отдельно в extra."""
    v=V.load('vlp',tag,k,n);bad=v[v.issue.notna()&(v.issue!='')];sk=bad.q.to_numpy();z=V.zones(tag,k,n)
    tz=V.transitions(z,'zone',sk);tj=V.transitions(z,'stable_J1',sk)
    a=[t for t in tz if t['frm']=='none'];c=[t for t in tj if (not t['frm']) and t['to']]
    un=[];q=z.q.to_numpy();s=z.stable_J1.to_numpy()                       # участки, неустойчивые при J = 1, правее главной границы
    if c:
        i=int(np.searchsorted(q,c[0]['q']))
        while i<len(q):
            if not s[i]:
                j=i
                while j+1<len(q) and not s[j+1]:j+=1
                un.append((q[i],q[j]));i=j+1
            else:i+=1
    return dict(case=tag,k=k,law=name(k),N=n,q_first=z.q.iat[0],q_last=z.q.iat[-1],nodes=len(v),no_steady=len(bad),no_steady_q=';'.join(f'{x:g}' for x in sk),
        zone_first=z.zone.iat[0],J1_first=bool(z.stable_J1.iat[0]),q_none=a[0]['q'] if a else np.nan,half_none=a[0]['half'] if a else np.nan,
        q_J1=c[0]['q'] if c else np.nan,half_J1=c[0]['half'] if c else np.nan,n_zone_changes=len(tz),n_J1_changes=len(tj),
        extra_J1=';'.join(f'{x:g}-{y:g}' for x,y in un))


def minjob(job):
    tag,k,n=job
    try:return job,V.vmin(tag,k,n)
    except (ArithmeticError,ValueError,RuntimeError):return job,None


def collect(nproc):
    """Сводная таблица: набор x замыкание x сетка. Сетка 200 для всех, 400 и 800 там, где карта посчитана и перепроверена."""
    rows=[];jobs=[(t,k,n) for t in V.TAGS for k in LAWS for n in V.MESH if V.done(t,k,n) and not (n==800 and t not in V.OLD)]
    cf=D/'spread_min.json';cache=json.loads(cf.read_text()) if cf.exists() else {}
    todo=[j for j in jobs if j[2]==N0 and f'{j[0]}|{j[1]}|{j[2]}' not in cache]
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(nproc) as pool:
            for j,m in pool.map(minjob,todo):cache[f'{j[0]}|{j[1]}|{j[2]}']=m
        cf.write_text(json.dumps(cache))
    for t,k,n in jobs:
        r=bounds(t,k,n);m=cache.get(f'{t}|{k}|{n}');r.update(q_min=m[0] if m else np.nan,p_min=m[1] if m else np.nan);rows.append(r)
    B=pd.DataFrame(rows);B.to_csv(D/'spread_bounds.csv',index=False);return B


def txt(r,col):
    """Граница текстом: число, либо почему его нет."""
    if col=='q_min':return num(r.q_min,1) if np.isfinite(r.q_min) else 'за сеткой'
    x=r[col]
    if np.isfinite(x):return num(x,1)
    first=r.zone_first!='none' if col=='q_none' else r.J1_first
    return f'< {r.q_first:g}' if first else f'нет до {r.q_last:g}'


def envelope(tag,n=N0):
    """Огибающая Рзаб по замыканиям в общих узлах по дебиту (узел берётся, если стационар есть у всех семи)."""
    P={}
    for k in LAWS:
        v=V.load('vlp',tag,k,n);v=v[v.issue.isna()|(v.issue=='')];P[k]=v.set_index('q').pwf
    T=pd.DataFrame(P).dropna().sort_index();T=T[T.index<=200.5];return T


def fig_bounds(B):
    b=B[B.N==N0].set_index(['case','k']);f,axs=plt.subplots(3,4,figsize=(15.5,10.2),sharey='row')
    for ci,(fam,ttl) in enumerate(V.FAMILY.items()):
        tags=sorted(A.GROUP[fam],key=lambda t:R.level(fam,t));x=np.array([R.level(fam,t) for t in tags])
        for ri,col in enumerate(QT):
            ax=axs[ri,ci];Y=np.array([[b.loc[(t,k)][col] for t in tags] for k in LAWS],float)
            ok=np.isfinite(Y).sum(0)>=2;lo=np.nanmin(np.where(np.isfinite(Y),Y,np.inf),0);hi=np.nanmax(np.where(np.isfinite(Y),Y,-np.inf),0)
            if ok.any():ax.fill_between(x[ok],lo[ok],hi[ok],color='#888',alpha=.2,lw=0)
            for k,y in zip(LAWS,Y):
                ax.plot(x,y,marker='o',ms=5.5 if k==70 else 4,lw=2.4 if k==70 else 1.2,ls=(0,(4,2)) if k in ADAPT else '-',color=LC[k],zorder=5 if k==70 else 3)
            ax.set_xticks(x);ax.set_xticklabels([f'{v:g}' for v in x]);ax.grid(alpha=.22)
            if ri==0:ax.set_title(ttl,fontsize=11,loc='left',fontweight='bold')
            if ri==2:ax.set_xlabel(ttl)
            if ci==0:ax.set_ylabel(QT[col]+',\nдебит жидкости, ст. м³/сут',fontsize=9)
            ax.tick_params(labelleft=True)
    h=[Line2D([],[],color=LC[k],lw=2.4 if k==70 else 1.2,ls=(0,(4,2)) if k in ADAPT else '-',marker='o',ms=4,label=name(k)+(' (адаптация)' if k in ADAPT else ' (оригинал)')) for k in LAWS]
    h.append(Line2D([],[],color='#888',alpha=.35,lw=8,label='размах по семи замыканиям'))
    f.legend(handles=h,loc='lower center',ncol=8,fontsize=9,frameon=False)
    f.suptitle('Разброс по замыканиям: где проходят границы устойчивости и минимум VLP. По горизонтали параметр семейства, по вертикали дебит жидкости\n'
               f'{R.base_text()}; в каждом семействе меняется один параметр. Линейная IPR, сетка {N0} ячеек, линейный анализ устойчивости стационара,\n'
               'шаг по дебиту 1 м³/сут до 40 и 4 м³/сут до 100. Точки нет: границы нет в посчитанном диапазоне дебитов (см. таблицы)',fontsize=9.5)
    f.tight_layout(rect=(0,.035,1,.925))
    for ext in ('png','svg'):f.savefig(FIG/f'spread_bounds.{ext}',dpi=140)
    plt.close(f)


def fig_vlp(B):
    b=B[B.N==N0].set_index(['case','k']);f,axs=plt.subplots(2,2,figsize=(13.5,9.6))
    for ax,(fam,ttl) in zip(axs.ravel(),V.FAMILY.items()):
        ends=[]
        for t in A.GROUP[fam]:
            col='#111111' if t=='base' else R.PAL[[x for x in A.GROUP[fam] if x!='base'].index(t)];T=envelope(t)
            if not len(T):continue
            q=T.index.to_numpy();ax.fill_between(q,T.min(axis=1),T.max(axis=1),color=col,alpha=.22,lw=0);ax.plot(q,T[70],color=col,lw=1.6)
            y=np.array([b.loc[(t,k)].q_J1 for k in LAWS],float);y=y[np.isfinite(y)]
            if len(y):
                qq=np.linspace(y.min(),y.max(),30);ax.plot(qq,np.interp(qq,q,T[70]),color=col,lw=6.5,alpha=.55,solid_capstyle='butt',zorder=4)
            x0=b.loc[(t,70)].q_J1
            if np.isfinite(x0):ax.plot([x0],[np.interp(x0,q,T[70])],'o',ms=5,mfc='white',mec=col,mew=1.4,zorder=6)
            ends.append((q[-1],T[70].iat[-1],f'{R.level(fam,t):g}',col))
        lo,hi=ax.get_ylim();ys=R.spread([e[1] for e in ends],.035*(hi-lo));xmax=max(e[0] for e in ends)
        for (x,y,s,c),yy in zip(ends,ys):ax.annotate(s,(x,y),xytext=(xmax*1.035,yy),fontsize=9.5,color=c,va='center',fontweight='bold',arrowprops=dict(arrowstyle='-',color='#999',lw=.6,shrinkA=0,shrinkB=2))
        ax.set_xlim(0,xmax*1.13);ax.set_title(ttl,fontsize=11,loc='left',fontweight='bold');ax.set_xlabel('Дебит жидкости, ст. м³/сут');ax.set_ylabel('Забойное давление, атм');ax.grid(alpha=.22)
    h=[Line2D([],[],color='#555',lw=1.6,label='VLP по BG14'),Line2D([],[],color='#555',alpha=.3,lw=9,label='размах Рзаб по семи замыканиям'),
       Line2D([],[],color='#555',alpha=.6,lw=6.5,label='размах границы устойчивости при J = 1 по замыканиям'),Line2D([],[],marker='o',mfc='white',mec='#555',ls='',ms=5,label='граница при J = 1 по BG14')]
    f.legend(handles=h,loc='lower center',ncol=4,fontsize=9.5,frameon=False)
    f.suptitle('VLP по семействам с полосой разброса по замыканиям. Цвет и число у кривой: значение параметра семейства\n'
               f'{R.base_text()}; в каждом семействе меняется один параметр. Замыкания: BG14, S-ref, S-WG, Nicklin, I*, HK*, Atlas.\n'
               f'Линейная IPR, сетка {N0} ячеек. Толстый отрезок на кривой: от самой левой до самой правой границы устойчивости при J = 1 среди семи замыканий\n'
               '(отложен вдоль VLP по BG14; у каждого замыкания своя кривая внутри полосы)',fontsize=9.3)
    f.tight_layout(rect=(0,.035,1,.91))
    for ext in ('png','svg'):f.savefig(FIG/f'spread_vlp.{ext}',dpi=140)
    plt.close(f)


def summary(B):
    """По каждому набору: BG14, наименьшее и наибольшее значение по замыканиям и у кого они."""
    b=B[B.N==N0];rows=[]
    for t in V.TAGS:
        w=b[b.case==t].set_index('k');r=dict(case=t)
        for col in QT:
            y=w[col].dropna();r[col+'_BG14']=w[col].get(70,np.nan);r[col+'_n']=len(y)
            if len(y):r.update({col+'_lo':y.min(),col+'_lo_law':name(y.idxmin()),col+'_hi':y.max(),col+'_hi_law':name(y.idxmax()),col+'_range':y.max()-y.min()})
        T=envelope(t);sp=T.max(axis=1)-T.min(axis=1)
        r.update(dp_max=float(sp.max()),dp_max_q=float(sp.idxmax()),dp_at30=float(sp.get(30.,np.nan)),dp_at60=float(sp.get(60.,np.nan)),dp_at200=float(sp.get(200.,np.nan)),p30_lo_law=name(T.loc[30.].idxmin()) if 30. in T.index else '',p30_hi_law=name(T.loc[30.].idxmax()) if 30. in T.index else '');rows.append(r)
    Sm=pd.DataFrame(rows);Sm.to_csv(D/'spread_summary.csv',index=False);return Sm


def trends(B):
    """Направление влияния параметра семейства на границу: по каждому замыканию отдельно.
    Если границы нет левее первого узла, она считается лежащей левее любого посчитанного значения."""
    b=B[B.N==N0].set_index(['case','k']);rows=[]
    for fam in V.FAMILY:
        tags=sorted(A.GROUP[fam],key=lambda t:R.level(fam,t))
        for col in ('q_none','q_J1'):
            for k in LAWS:
                y=np.array([b.loc[(t,k)][col] if np.isfinite(b.loc[(t,k)][col]) else b.loc[(t,k)].q_first-.5 for t in tags]);d=np.diff(y)
                rows.append(dict(family=fam,col=col,k=k,law=name(k),first=y[0],last=y[-1],trend='растёт' if (d>=0).all() and y[-1]>y[0] else ('падает' if (d<=0).all() and y[-1]<y[0] else 'не монотонно')))
    Tr=pd.DataFrame(rows);Tr.to_csv(D/'spread_trends.csv',index=False);return Tr


def position(B):
    """Где BG14 стоит среди семи замыканий: сколько наборов, в которых он крайний, и отличие от медианы остальных шести."""
    b=B[B.N==N0];rows=[]
    for col in QT:
        for t in V.TAGS:
            w=b[b.case==t].set_index('k')[col].dropna()
            if 70 in w.index and len(w)>=5:rows.append(dict(col=col,case=t,bg=w[70],med=float(w.drop(70).median()),right=bool(w[70]>=w.max()-1e-9),left=bool(w[70]<=w.min()+1e-9)))
    Po=pd.DataFrame(rows);Po['d']=Po.bg-Po.med;Po.to_csv(D/'spread_position.csv',index=False);return Po


# ---------- Проверка расчётом во времени: один набор и дебит, два замыкания с противоположным выводом ----------
TD=D/'spread_time'
TJOBS=[(f'gor50_q20_{name(k)}_400{sfx}',k,400,'gor50',20.,1.,dt,168,tol,3600) for k in (30,70) for sfx,dt,tol in (('',20,1.),('_dt10',10,1.),('_tol',20,.01))]

def time_run(nproc):
    """Расчёт во времени тем же интегратором, что в vlp.py (BDF2, поправка Ньютона на каждом шаге). Файлы кладутся в data/spread_time."""
    TD.mkdir(exist_ok=True);V.OUT=TD
    try:V.run(V.timeprof,[j for j in TJOBS if not (TD/f'prof_{j[0]}.npz').exists()],nproc)
    finally:V.OUT=D


def time_summary():
    import pi as S
    rows=[];V.OUT=TD
    try:
        for j in TJOBS:
            if not (TD/f'prof_{j[0]}.npz').exists():continue
            d,m,hh,P,Lq=V.prof(j[0]);Pt=S.Point(m['k'],m['N'],m['q'],m['case']);nu,sg,om=Pt.spectrum(1/m['J'],True);r=S.growth(d);tail=d[d.hour>=d.hour.iat[-1]-6]
            sf,pf,rf=V.fit_mode(d,sg,om) if m['reason']!='horizon' else (np.nan,np.nan,np.nan)
            rows.append(dict(key=m['key'],law=m['law'],N=m['N'],q=m['q'],J=m['J'],pres=m['pres'],pwf0=m['pwf0'],dt=m['dt'],tol=m['tol'],end=m['end'],reason=m['reason'],sigma_lin=sg,
                period_lin=120*np.pi/om if om>1e-9 else np.nan,nunst=nu,sigma_time=r['sigma_time'],period_time=r['period_time'],sigma_fit=sf,period_fit=pf,
                maxdp=float(np.abs(d.delta_p).max()),tail6=float(np.ptp(tail.delta_p)),q_end=d.qout.iat[-1],qin_end=d.qin.iat[-1],pwf_end=d.pwf.iat[-1]))
    finally:V.OUT=D
    t=pd.DataFrame(rows)
    if len(t):
        t['sigma_obs']=t.sigma_time.where(t.reason=='horizon',t.sigma_fit);t['decayed']=(t.reason=='horizon')&(t.tail6<1e-6);t.to_csv(D/'spread_time.csv',index=False)
    return t


def fig_time(t):
    V.OUT=TD
    try:
        f,axs=plt.subplots(1,2,figsize=(13,4.3))
        for ax,k in zip(axs,(30,70)):
            for r,c,lw in zip(t[t.law==name(k)].itertuples(),('#111','#d62728','#1f77b4'),(1.6,1.,1.)):
                d=V.prof(r.key)[0];ax.plot(d.hour,d.delta_p,color=c,lw=lw,ls='-' if c=='#111' else (0,(3,2)),label=f"шаг {r.dt} с, допуск {'×0,01' if r.tol<1 else 'базовый'}: {R.RU.get(r.reason,r.reason)}, {num(r.end,1)} ч")
            ax.set_title(f'{name(k)}: σ по спектру {num(float(t[t.law==name(k)].sigma_lin.iat[0]),4)} 1/ч',fontsize=10,loc='left');ax.set_xlabel('Время, ч');ax.set_ylabel('Отклонение Рзаб от стационара, атм');ax.grid(alpha=.22);ax.legend(fontsize=8,frameon=False)
        axs[0].set_xlim(0,12);axs[0].set_title(axs[0].get_title(loc='left')+'. Показаны первые 12 ч из 168',fontsize=10,loc='left')
        f.suptitle(f"Один и тот же набор и дебит, два замыкания. {cond('gor50',400)},\nq₀ = 20 м³/сут, линейная IPR, J = 1, возмущение Рпл 0,01 атм на 600 с. Шкалы на панелях разные: затухающий и растущий процессы показаны отдельно",fontsize=9.5)
        f.tight_layout(rect=(0,0,1,.92));f.savefig(FIG/'spread_time.png',dpi=130);plt.close(f)
    finally:V.OUT=D


def build(nproc=4):
    FIG.mkdir(exist_ok=True);B=collect(nproc);b=B[B.N==N0];miss=[f'{short(t)}: {name(k)}' for t in V.TAGS for k in LAWS if not len(b[(b.case==t)&(b.k==k)])]
    if miss:raise SystemExit('не посчитано на сетке 200: '+'; '.join(miss))
    Sm=summary(B);Tr=trends(B);Po=position(B);fig_bounds(B);fig_vlp(B);bi=b.set_index(['case','k']);si=Sm.set_index('case');T=[]
    def tab(col):
        rows=[]
        for fam in V.FAMILY:
            for t in A.GROUP[fam]:
                s=si.loc[t];rows.append([V.FAMILY[fam].split(',')[0],f'{R.level(fam,t):g}']+[txt(bi.loc[(t,k)],col) for k in LAWS]+
                    [f"{num(s[col+'_lo'],1)} … {num(s[col+'_hi'],1)}" if s[col+'_n']>1 else 'нет',f"{s[col+'_lo_law']} / {s[col+'_hi_law']}" if s[col+'_n']>1 else 'нет'])
        return table(['Семейство','Значение']+[name(k) for k in LAWS]+['Размах','Крайние: слева / справа'],rows)
    bad=b[b.no_steady>0];ex=b[b.extra_J1.fillna('')!='']
    mesh=[]
    for t in V.TAGS:
        for k in LAWS:
            w=B[(B.case==t)&(B.k==k)].set_index('N')
            if len(w)>1:mesh.append([short(t),name(k),' / '.join(str(n) for n in w.index)]+[' / '.join(txt(w.loc[n],c) for n in w.index) for c in ('q_none','q_J1')])
    shift=[];
    for t in V.TAGS:
        for k in LAWS:
            w=B[(B.case==t)&(B.k==k)].set_index('N')
            for c in ('q_none','q_J1'):
                y=w[c].dropna()
                if len(y)>1 and len(y)==len(w):shift.append(dict(case=t,k=k,col=c,d=float(y.max()-y.min())))
                elif len(w)>1 and 0<len(y)<len(w):shift.append(dict(case=t,k=k,col=c,d=np.nan))
    Sh=pd.DataFrame(shift);Sh.to_csv(D/'spread_mesh.csv',index=False)
    tm=time_summary();TS=''
    if len(tm):
        fig_time(tm)
        TS=f"""## Проверка расчётом во времени

Набор и дебит, где замыкания расходятся сильнее всего: {cond('gor50',400)}, q₀ = 20 м³/сут, J = 1. По спектру стационар по S-ref устойчив, по BG14 неустойчив. Прямой расчёт 168 ч, возмущение Рпл 0,01 атм на первые 600 с, поправка Ньютона на каждом шаге; повторено с шагом 10 с и с допуском Ньютона ×0,01. Темп по ряду: для дошедших до конца по огибающей экстремумов, для остановившихся подгонкой экспоненты с косинусом на участке до отклонения 0,2 атм.

{{{{fig:spread_time|Расчёт во времени: S-ref и BG14 в одной точке, сетка 400 ячеек}}}}

{table(['Замыкание','Шаг, с','Допуск','Рпл, атм','σ спектр, 1/ч','σ по ряду, 1/ч','Период, мин (спектр / ряд)','Итог','Конец, ч','Наиб. отклонение Рзаб, атм','Размах Рзаб за последние 6 ч, атм','Приток / вынос в конце, м³/сут'],[[r.law,r.dt,'×0,01' if r.tol<1 else 'база',num(r.pres,1),num(r.sigma_lin,4),num(r.sigma_obs,4),f"{num(r.period_lin,1)} / {num(r.period_time if r.reason=='horizon' else r.period_fit,1)}",R.RU.get(r.reason,r.reason),num(r.end,1),num(r.maxdp,4),num(r.tail6,4),f'{num(r.qin_end,1)} / {num(r.q_end,1)}'] for r in tm.itertuples()])}
"""
    T.append(f"""# Шаг 3, дополнение. Разброс по замыканиям

В основном отчёте шага 3 кривые VLP и зоны устойчивости построены по одному замыканию, BG14. Здесь те же {len(V.TAGS)} наборов пересчитаны ещё по шести гладким замыканиям, чтобы видеть, насколько картина зависит от выбора формулы скольжения: оригиналы S-ref и S-WG (Shi и др. 2005), Nicklin; адаптации I*, HK*, Atlas (прежний «Shi» с Fv по T2Well). Оригиналы с картами режимов (I+MI, HK88) сюда не входят: у них стационар есть не при любом дебите и спектр считается при закреплённых режимах (шаг 2b).

{R.base_text()}. Линейная IPR, сетка {N0} ячеек, тот же линейный анализ устойчивости стационара, что в шагах 2 и 3; на {N0} ячейках каждое окно проверяется полным спектром. Три величины для каждого набора и замыкания:

* **левее неустойчиво при любом J**: дебит, левее которого стационар неустойчив при любом J от 0,01 до 100;
* **граница при J = 1**: дебит, левее которого стационар неустойчив при J = 1 ст. м³/(сут·атм);
* **минимум VLP**.

Граница дана как середина интервала между соседними узлами по дебиту (шаг 1 м³/сут до 40, то есть ± 0,5; от 40 до 100 шаг 4, то есть ± 2). Если смен устойчивости несколько, в таблицах стоит первая слева, остальные перечислены отдельно. Это свойства численной модели DynWell, а не скважины: модель не сверена с OLGA и промысловыми данными.

{{{{fig:spread_bounds|Границы устойчивости и минимум VLP по семи замыканиям, сетка {N0} ячеек}}}}

{{{{fig:spread_vlp|VLP по семействам с полосой разброса по замыканиям, сетка {N0} ячеек}}}}

## Левее неустойчиво при любом J, дебит, м³/сут

«< 4» (или «< 6»): уже в первом посчитанном узле есть устойчивое окно по J. «нет до 200»: устойчивого окна нет ни в одном узле.

{tab('q_none')}
## Граница устойчивости при J = 1, дебит, м³/сут

{tab('q_J1')}
## Минимум VLP, дебит, м³/сут

{tab('q_min')}
## Направление влияния параметра по каждому замыканию

Как меняется граница при росте параметра семейства от наименьшего значения к наибольшему: «растёт» или «падает», если изменение монотонно по всем значениям, иначе «не монотонно».

{table(['Семейство','Граница']+[name(k) for k in LAWS],[[V.FAMILY[fam].split(',')[0],QT[col]]+[Tr[(Tr.family==fam)&(Tr.col==col)&(Tr.k==k)].trend.iat[0] for k in LAWS] for fam in V.FAMILY for col in ('q_none','q_J1')])}
Место BG14 среди семи замыканий (наборы, где граница есть хотя бы у пяти замыканий):

{table(['Величина','Наборов','BG14 самый правый','BG14 самый левый','BG14 минус медиана остальных шести: от … до, м³/сут','в среднем'],[[QT[c],len(w),int(w.right.sum()),int(w.left.sum()),f'{num(w.d.min(),1)} … {num(w.d.max(),1)}',num(w.d.mean(),1)] for c in QT for w in [Po[Po.col==c]]])}
## Размах забойного давления по замыканиям, атм

Разница между наибольшим и наименьшим Рзаб среди семи замыканий при одном дебите.

{table(['Набор','q = 30','q = 60','q = 200','Наибольший размах','при q, м³/сут'],[[short(t),num(si.loc[t].dp_at30,1),num(si.loc[t].dp_at60,1),num(si.loc[t].dp_at200,1),num(si.loc[t].dp_max,1),f'{si.loc[t].dp_max_q:g}'] for t in V.TAGS])}
{TS}## Вторые зоны и пропуски

Участки правее главной границы, где стационар при J = 1 снова неустойчив (первый и последний неустойчивый узел, м³/сут): {'; '.join(f'{short(r.case)}, {r.law}: {r.extra_J1}' for r in ex.itertuples()) or 'нет'}. Для 13 наборов, посчитанных в этом шаге, шаг по дебиту правее 100 м³/сут равен 20, поэтому узкая вторая зона там может быть пропущена; для базы, штуцера 20 мм и воды 20 % сетка по дебиту гуще (шаг 2 от 96 до 130).

Дебиты, при которых стационар не найден: {'; '.join(f'{short(r.case)}, {r.law}: {r.no_steady_q}' for r in bad.itertuples()) or 'нет'}.

## Чувствительность к сетке

Там, где карта есть на нескольких сетках (перепроверенная полным спектром): база, штуцер 20 мм и вода 20 % для всех семи замыканий на 200 / 400 / 800 (из шага 2); остальные 13 наборов на 200 / 400: {'; '.join(f'{name(k)} {int(((B.N==400)&(B.k==k)&(~B.case.isin(V.OLD))).sum())} из 13' for k in LAWS)}. Сдвиг границы между сетками: {('не больше '+num(float(Sh.d.max()),1)+' м³/сут; сдвиг больше одного узла (1 м³/сут) в '+str(int((Sh.d>1.01).sum()))+' случаях из '+str(int(Sh.d.notna().sum()))+('; граница есть не на всех сетках в '+str(int(Sh.d.isna().sum()))+' случаях' if Sh.d.isna().any() else '')) if len(Sh) else 'нет данных'}.

{table(['Набор','Замыкание','Сетки','Левее неустойчиво при любом J','Граница при J = 1'],mesh)}
""")
    (HERE/'spread_body.md').write_text(''.join(T),encoding='utf8')
    tail=(HERE/'spread_conclusions.md').read_text(encoding='utf8') if (HERE/'spread_conclusions.md').exists() else ''
    text=''.join(T)+tail
    rep=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'![{m[2]}](figures/{m[1]}.png)\n\n*{m[2]}*',text)
    git=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'*Рисунок «{m[2]}»: `figures/{m[1]}.png` в архиве и в PDF.*',text)
    (HERE/'spread_report.md').write_text(rep,encoding='utf8');(HERE/'SPREAD.md').write_text(git,encoding='utf8')
    subprocess.run(['pandoc','spread_report.md','-f','gfm','-t','html','-s','--metadata','title=DynWell. Шаг 3, дополнение. Разброс по замыканиям','-c','style.css','-o','spread_report.html'],cwd=HERE,check=True)
    from weasyprint import HTML
    HTML(str(HERE/'spread_report.html')).write_pdf(str(HERE/'DynWell_Step3_Spread.pdf'))
    print('spread ok');return B,Sm


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',nargs='?',default='report');ap.add_argument('--jobs',type=int,default=4);args=ap.parse_args()
    if args.stage in ('time','all'):time_run(args.jobs)
    if args.stage in ('report','all'):build(args.jobs)
