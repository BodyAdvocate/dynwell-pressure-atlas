"""Сборка отчёта шага 2: таблицы, рисунки, README.md, report.md и PDF. Числа берутся только из data/."""
import json,subprocess
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import pi as S
import compare as C,atlas as A

HERE=Path(__file__).resolve().parent;D=HERE/'data';FIG=HERE/'figures'
GREEN,ORANGE,RED='#9fd3a8','#f6c98b','#eda29b'
def num(x,nd=2):
    return '–' if x is None or (isinstance(x,float) and not np.isfinite(x)) else f'{x:.{nd}f}'.replace('.',',')
RU={'horizon':'дошёл до конца, 168 ч','outside':'выход за пределы модели','newton':'нет сходимости Ньютона'}
def table(head,rows):
    return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join([':--']+['--:']*(len(head)-1))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])+'\n'
def cond(tag,n=None):
    r,w,d,c=A.CASES[tag];t=f'ГФ {r:g} м³/м³, вода {w:g} %, НКТ {d:g} мм, штуцер {c:g} мм, глубина 2500 м'
    return t+(f', сетка {n} ячеек' if n else '')
def load(name,tag,k,n):return pd.read_csv(D/f'{name}_{tag}_{k}_{n}.csv')
def have(name,tag,k,n):return (D/f'{name}_{tag}_{k}_{n}.csv').exists()
def allcsv(name):return pd.concat([load(name,t,k,n) for n in S.MESH for t in S.TAGS for k in S.LAWS if have(name,t,k,n)],ignore_index=True)
def done(tag,n):
    """Сетка n для скважины tag досчитана: есть перепроверка полным спектром и уточнённые границы по всем замыканиям."""
    return all(have('fixedcrit',tag,k,n) and (n==200 or have('verify',tag,k,n)) for k in S.LAWS)
def best(tag):return max(n for n in S.MESH if done(tag,n))


def bars(ax,v,st):
    q=v.q.to_numpy();e=np.r_[q[0],.5*(q[1:]+q[:-1]),q[-1]]
    for i,r in enumerate(v.itertuples()):
        x=[e[i],e[i+1]];ax.fill_between(x,S.SMIN,1/S.SMIN,color=ORANGE,lw=0)
        if r.s_static>S.SMIN:ax.fill_between(x,1/r.s_static,1/S.SMIN,color=RED,lw=0)
        for w in st[st.q==r.q].itertuples():ax.fill_between(x,w.J_lo,w.J_hi,color=GREEN,lw=0)


def fig_map(tag,n=800):
    f,axs=plt.subplots(2,4,figsize=(15,7.2),sharex=True,sharey=True);axs=axs.ravel()
    for ax,k in zip(axs,S.LAWS):
        v=load('vlp',tag,k,n);v=v[v.issue.isna()];st=load('stable',tag,k,n);p=load('path',tag,k,n);bars(ax,v,st)
        for pres,d in p.groupby('pres'):
            d=d[d.s>0];ax.plot(d.q,d.J,'k--',lw=.8);i=d.J.between(.03,60)
            if i.any():ax.text(d.q[i].iloc[-1],d.J[i].iloc[-1],f'{pres:g}',fontsize=6,va='bottom')
        qm=v.q[v.pwf.idxmin()];ax.plot([qm],[.012],'k^',ms=7);ax.set_yscale('log');ax.set_ylim(.01,100);ax.set_xlim(6,200)
        ax.set_title(C.NAME[k],fontsize=10);ax.grid(alpha=.25)
    axs[-1].axis('off')
    for c,t in ((GREEN,'устойчиво'),(ORANGE,'колебательная неустойчивость'),(RED,'апериодическая: IPR положе VLP')):axs[-1].fill_between([],[],[],color=c,label=t)
    axs[-1].plot([],[],'k--',lw=.8,label='путь при Рпл = const, подпись в атм');axs[-1].plot([],[],'k^',label='минимум VLP');axs[-1].legend(loc='center',fontsize=9,frameon=False)
    for ax in axs[4:7]:ax.set_xlabel('Дебит жидкости в рабочей точке, ст. м³/сут')
    for ax in axs[::4]:ax.set_ylabel('J, ст. м³/(сут·атм)')
    f.suptitle(f'Карта устойчивости в координатах дебит и J. {cond(tag,n)}. Линейная IPR, линейный анализ',fontsize=10)
    f.tight_layout();f.savefig(FIG/f'map_{tag}.png',dpi=130);plt.close(f)


def classify(tag,k,n,pres,Js):
    """0 нет рабочей точки, 1 точки есть, устойчивых нет, 2 есть устойчивая, 3 точка правее q = 200, 4 точка, если есть, левее q = 6."""
    v=load('vlp',tag,k,n);v=v[v.issue.isna()];st=load('stable',tag,k,n);q=v.q.to_numpy();pw=v.pwf.to_numpy()
    wins=[st[st.q==x][['s_lo','s_hi']].to_numpy() for x in q];out=np.zeros((len(Js),len(pres)),int)
    for b,p in enumerate(pres):
        s=(p-pw)/q
        for a,J in enumerate(Js):
            f=s-1/J;cr=np.flatnonzero(f[:-1]*f[1:]<0);state=0
            for i in cr:
                m=i if abs(f[i])<abs(f[i+1]) else i+1;ok=any(lo<1/J<hi for lo,hi in wins[m]);state=max(state,2 if ok else 1)
            if state==0 and f[-1]>0:state=3
            if state==0 and p>pw[0]:state=4
            out[a,b]=state
    return out


def fig_pres(tag='base',n=800):
    from matplotlib.colors import ListedColormap
    f,axs=plt.subplots(2,4,figsize=(15,7.2),sharex=True,sharey=True);axs=axs.ravel();lo,hi=min(S.PRES[tag])-12,max(S.PRES[tag])+12
    pres=np.arange(lo,hi+.01,.5);Js=np.geomspace(.1,30,140);cm=ListedColormap(['#d9d9d9',ORANGE,GREEN,'#e3f2e5','#c9d6ea'])
    for ax,k in zip(axs,S.LAWS):
        ax.pcolormesh(pres,Js,classify(tag,k,n,pres,Js),cmap=cm,vmin=0,vmax=4,shading='nearest',rasterized=True)
        c=load('fixedcrit',tag,k,n);t=c[c.kind.str.startswith('кас')];h=c[c.kind=='колебательная']
        ax.plot(t.pres,t.J,'ks',ms=4);ax.plot(h.pres,h.J,'o',color='#c0392b',ms=4)
        for p in S.PRES[tag]:ax.axvline(p,color='grey',lw=.5,ls=':')
        ax.set_yscale('log');ax.set_ylim(.1,30);ax.set_xlim(lo,hi);ax.set_title(C.NAME[k],fontsize=10)
    ax=axs[-1];ax.axis('off')
    for c,t in ((GREEN,'есть устойчивая рабочая точка'),(ORANGE,'рабочие точки есть, устойчивых нет'),('#d9d9d9','рабочей точки нет: Рпл ниже VLP при q от 6 до 200'),('#c9d6ea','рабочая точка, если есть, левее q = 6, не считалась'),('#e3f2e5','рабочая точка правее q = 200, не считалась')):ax.fill_between([],[],[],color=c,label=t)
    ax.plot([],[],'ks',ms=4,label='касание IPR и VLP, уточнено');ax.plot([],[],'o',color='#c0392b',ms=4,label='колебательная граница, уточнена');ax.legend(loc='center',fontsize=8.5,frameon=False)
    for ax in axs[4:7]:ax.set_xlabel('Пластовое давление, атм')
    for ax in axs[::4]:ax.set_ylabel('J, ст. м³/(сут·атм)')
    f.suptitle(f'Постановка (б) в координатах Рпл и J. {cond(tag,n)}. Линейная IPR, линейный анализ. Цвет по узлам карты, значки по уточнённым расчётам',fontsize=9.5)
    f.tight_layout();f.savefig(FIG/f'pres_{tag}.png',dpi=130);plt.close(f)


def fig_mesh(tag='base'):
    f,axs=plt.subplots(1,4,figsize=(15,4.2),sharey=True)
    for ax,k in zip(axs,(3,30,5,70)):
        for n,c in zip(S.MESH,('#7f8c8d','#2980b9','#c0392b')):
            st=load('stable',tag,k,n);st=st[st.q<=40].sort_values('J_hi').groupby('q').tail(1)
            ax.plot(st.q,st.J_lo.where(st.J_lo>1.01*S.SMIN),'-o',ms=3,color=c,label=f'{n} ячеек');ax.plot(st.q,st.J_hi.where(st.J_hi<99),'--',color=c)
        ax.set_yscale('log');ax.set_ylim(.05,20);ax.set_xlim(14,40);ax.grid(alpha=.25);ax.set_title(C.NAME[k],fontsize=10);ax.set_xlabel('Дебит в рабочей точке, ст. м³/сут')
    axs[0].set_ylabel('Границы окна J, ст. м³/(сут·атм)');axs[0].legend(fontsize=8)
    f.suptitle(f'Окно устойчивости по J при сохранённой рабочей точке на трёх сетках. Сплошная: колебательная граница, пунктир: апериодическая. {cond(tag)}',fontsize=9)
    f.tight_layout();f.savefig(FIG/f'mesh_{tag}.png',dpi=130);plt.close(f)


def fig_time(t,keys,name,title):
    f,axs=plt.subplots(len(keys)//2,2,figsize=(13,2.9*(len(keys)//2)),squeeze=False)
    for ax,key in zip(axs.ravel(),keys):
        d,m=S.tseries(key);r=t[t.key==key].iloc[0];ax.plot(d.hour,d.delta_p,lw=.7,color='#c0392b' if r.sigma_lin>0 else '#27ae60')
        ax.set_title(f"{m['law']}, {m['N']} ячеек, J = {num(m['J'],3)}, q₀ = {num(m['q'],2)}, Рпл = {num(m['pres'],2)} атм, шаг {m['dt']} с\nσ спектр {num(r.sigma_lin,4)} 1/ч, σ по ряду {num(r.sigma_time,4)} 1/ч, итог: {RU.get(m['reason'],m['reason'])}",fontsize=8)
        ax.set_xlabel('Время, ч');ax.set_ylabel('Рзаб − Рзаб₀, атм');ax.grid(alpha=.25)
    f.suptitle(title+'.\nШкалы давления у панелей разные: затухающие и растущие процессы показаны отдельно',fontsize=8.5);f.tight_layout();f.savefig(FIG/f'{name}.png',dpi=130);plt.close(f)


def control():
    rows=[]
    for n in S.MESH:
        v=load('vlp','base',3,n);i=np.flatnonzero((v.sigma_J1.to_numpy()[:-1]>0)&(v.sigma_J1.to_numpy()[1:]<0))[-1]
        q=brentq(lambda z:S.Point(3,n,z,'base').spectrum(1.,n==200)[1],v.q[i],v.q[i+1],xtol=1e-4)
        w=load('stable','choke20',3,n);w=w[np.isclose(w.q,108.58964722)]
        rows.append(dict(N=n,q_J1=q,Jlo_108=w.J_lo.max(),Jhi_108=w.J_hi[w.J_lo.idxmax()]))
    c=pd.DataFrame(rows);c.to_csv(D/'control.csv',index=False);return c


def win(tag,k,n,q):
    w=load('stable',tag,k,n);w=w[np.isclose(w.q,q)].sort_values('J_lo')
    f=lambda a,b:('< 0,01' if a<1.01*S.SMIN else num(a,3))+' … '+('> 100' if b>99 else num(b,3))
    return '; '.join(f(a,b) for a,b in zip(w.J_lo,w.J_hi)) or 'нет'


def cell(fc,tag,k,n,pres,kind):
    d=fc[(fc.case==tag)&(fc.k==k)&(fc.N==n)&np.isclose(fc.pres,pres)&(fc.kind.str.startswith(kind)|((kind=='кол')&(fc.kind=='не уточнена')))].sort_values('q')
    pmin=load('vlp',tag,k,n).pwf.min()
    if pres<=pmin:return f'точки нет (мин. VLP {num(pmin,1)} атм)'
    if kind=='кол':return '; '.join((f"≈ {num(r.J,2)} (q ≈ {num(r.q,1)}, не уточнена)" if r.kind=='не уточнена' else f"{num(r.J,3)} (q {num(r.q,1)}, T {num(r.period_min,0)} мин{'' if r.verified else ', не подтв.'})") for r in d.itertuples()) or 'нет'
    return '; '.join(f"{num(r.J,3)} (q {num(r.q,1)}){' макс.' if 'макс' in r.kind else ''}" for r in d.itertuples()) or 'нет'


def build():
    FIG.mkdir(exist_ok=True);sel=json.loads((D/'selftest.json').read_text());ctl=control()
    fc=allcsv('fixedcrit');t=pd.read_csv(D/'time.csv');vl=allcsv('vlp')
    missing=t[t.reason=='расчёт не выполнен'];t=t[t.reason!='расчёт не выполнен'].reset_index(drop=True)
    ver=pd.concat([load('verify',tg,k,n) for n in S.MESH[1:] for tg in S.TAGS for k in S.LAWS if have('verify',tg,k,n)],ignore_index=True)
    nb={tg:best(tg) for tg in S.TAGS};undone=[f'{A.CASES[tg][3]:g} мм, вода {A.CASES[tg][1]:g} %: {n} ячеек' for tg in S.TAGS for n in S.MESH if not done(tg,n)]
    chk=allcsv('check');st=allcsv('stable')
    for tag in S.TAGS:fig_map(tag,nb[tag])
    fig_pres('base');fig_mesh('base')
    kb=[f'b_{k}_800_{s}' for k in (3,30) for s in ('lo','hi')];ka=[f'a_3_800_q20_{s}' for s in ('below','mid','above')]+['a_3_800_q30_above']
    kb=[k for k in kb if k in set(t.key)];ka=[k for k in ka if k in set(t.key)]
    kb=kb[:len(kb)//2*2];ka=ka[:len(ka)//2*2]
    if kb:fig_time(t,kb,'time_b','Постановка (б): Рпл = 200 атм, J на 10 % ниже и выше колебательной границы. '+cond('base'))
    if ka:fig_time(t,ka,'time_a','Постановка (а): рабочая точка сохранена, J ниже окна, внутри и выше. '+cond('base'))
    fc.to_csv(D/'summary_fixed.csv',index=False)
    vs=ver.groupby(['N','verdict']).size().unstack(fill_value=0);vs.to_csv(D/'summary_verify.csv')
    slope=vl.assign(err=(vl.s_static+vl.slope_fd).abs()).groupby('law').err.max()
    names=[C.NAME[k] for k in S.LAWS];P=S.PRES['base']
    A8=lambda pres,kind:fc[(fc.case=='base')&(fc.k==3)&(fc.N==800)&np.isclose(fc.pres,pres)&fc.kind.str.startswith(kind)]
    h200=fc[(fc.case=='base')&(fc.N==800)&np.isclose(fc.pres,200)&(fc.kind=='колебательная')].sort_values('q').groupby('k').tail(1)
    hm=fc[(fc.case=='base')&np.isclose(fc.pres,200)&(fc.kind=='колебательная')].sort_values('q').groupby(['k','N']).tail(1).set_index(['k','N'])
    tb=t[t.key.str.startswith('b_')];ta=t[t.key.str.startswith('a_')]
    T=[]
    T.append(f"""# Шаг 2. Критический коэффициент продуктивности

**Главное.** В этой численной модели граница по PI зависит от того, что держать постоянным. При сохранённой рабочей точке у скважины на падающей ветви VLP есть окно устойчивости по J: сверху его ограничивает касание IPR и VLP (апериодический уход), снизу колебательная граница. При постоянном пластовом давлении то же самое выглядит иначе: есть минимальный J, ниже которого рабочей точки нет, и отдельный J, ниже которого точка есть, но колеблется. Для базовой скважины и прежнего Atlas на 800 ячейках: при Рпл = 170 атм фонтанирование возможно только при J выше {num(A8(170,'кас').J.min(),2)}, при Рпл = 200 атм касания в просчитанном диапазоне дебитов (от 6 м³/сут) нет, но ниже J = {num(A8(200,'кол').J.max(),3)} рабочая точка колебательно неустойчива.

Это линейный анализ стационарных точек одномерной drift-flux модели плюс {len(t)} прямых расчётов во времени. Модель не валидирована по OLGA или скважинным данным, выводы на реальную скважину не переносятся.

Условия: {cond('base')} (база), а также штуцер 20 мм и вода 20 %. Линейная IPR, сетки 200, 400 и 800 ячеек. Замыкания: {', '.join(names)}. Atlas здесь прежний «Shi с Fv» (модификация T2Well), S-ref и S-WG наборы Shi 2005, I\\* и HK\\* наши адаптации, BG14 Bhagwat и Ghajar, см. [originals/README.md](../originals/README.md).

## Как считали

В системе DynWell коэффициент продуктивности J входит в якобиан одним элементом: `dF[0]/dx[0] = B00(J=1) + κ(1 − 1/J)`. Поэтому для стационара с дебитом q характеристическое уравнение при любом J имеет вид `1 + κ(1 − s)·g(λ) = 0`, где `s = 1/J`, `g(λ) = [(B − λL)⁻¹]₀₀`. Отсюда две границы по J в одной рабочей точке:

* апериодическая, `λ = 0`: `s = 1 + 1/(κ g(0))`. Она должна совпасть с наклоном VLP: `1/J = −dРзаб/dq`;
* колебательная, `λ = iω`: все ω, где `s(ω) = 1 + 1/(κ g(iω))` вещественно и положительно. Частоты перебираются на сетке 100 точек на декаду (периоды от 2 с до 230 сут), корни уточняются.

Обе постановки это одна карта в координатах q и J. Постановка (а): вертикаль q = const, Рпл = Рзаб + q/J. Постановка (б): линия `J = q/(Рпл − Рзаб(q))` на той же карте, её минимум это касание IPR и VLP.

Проверки представления (`selftest`, база, Atlas, 200 ячеек, q = 30): при смене J меняется только элемент (0,0) якобиана; `s` апериодической границы {num(sel['s_static'],6)} против {num(sel['minus_slope_fd'],6)} по конечной разности VLP; спектр через `g` совпал с `compare.mode`. По всем {len(vl)} стационарам наибольшее расхождение апериодической границы с наклоном VLP: {', '.join(f'{k} {v:.1e}'.replace('.',',') for k,v in slope.items())} атм/(м³/сут).

Между границами знак устойчивости проверен прямым спектром в середине каждого окна: {len(chk)} расчётов.

**Найденная проблема метода.** На 400 и 800 ячейках карта сначала считалась по 32 модам около нуля, как в прежних шагах. Этот приём пропускает быстро растущие моды. Все окна, заявленные устойчивыми, перепроверены полным спектром:

{table(['Сетка']+list(vs.columns),[[n]+list(vs.loc[n]) for n in vs.index])}
В итоговых таблицах остались только подтверждённые окна. Прежние выводы шагов 1.1 и 1.2, сделанные по 32 модам, этим способом отдельно не перепроверялись.

## Сверка с прежними результатами

{table(['Сетка','Граница роста при J = 1, база, Atlas, м³/сут','Окно J при q = 108,59, штуцер 20 мм, Atlas'],[[r.N,num(r.q_J1,2),num(r.Jlo_108,3)+' … '+num(r.Jhi_108,3)] for r in ctl.itertuples()])}
В истории проекта: граница 16,95 на 200 ячейках для Shi в atlas.py; окно 4,414 … 4,739 на 800 ячейках получено на более ранней модели slip-study, где PVT и код другие.

## Постановка (а): рабочая точка сохранена

{{{{fig:map_base|Карта устойчивости, база, 800 ячеек}}}}

Окно устойчивости по J, база, 800 ячеек. «Нет» означает, что при этом дебите устойчивого J в диапазоне от 0,01 до 100 нет.

{table(['Замыкание','q = 20','q = 24','q = 30','q = 36'],[[C.NAME[k]]+[win('base',k,800,q) for q in (20,24,30,36)] for k in S.LAWS])}
Верхняя граница окна это наклон VLP. Нижняя, колебательная, зависит и от замыкания, и от сетки:

{{{{fig:mesh_base|Окно по J на трёх сетках}}}}

## Постановка (б): пластовое давление постоянно

{{{{fig:pres_base|Карта в координатах Рпл и J, база, 800 ячеек}}}}

Минимальный J, при котором рабочая точка существует (касание IPR и VLP), база, 800 ячеек. В скобках дебит в точке касания. «Нет» значит, что в диапазоне дебитов от 6 до 200 м³/сут касания нет: рабочая точка находится при любом J, для которого она попадает в этот диапазон. «Точки нет» значит, что Рпл ниже минимума VLP и скважина в этой модели не фонтанирует ни при каком J.

{table(['Замыкание']+[f'Рпл {p:g}' for p in P],[[C.NAME[k]]+[cell(fc,'base',k,800,p,'кас') for p in P] for k in S.LAWS])}
J колебательной границы: ниже него рабочая точка есть, но возмущения растут. В скобках дебит и период на границе.

{table(['Замыкание']+[f'Рпл {p:g}' for p in P],[[C.NAME[k]]+[cell(fc,'base',k,800,p,'кол') for p in P] for k in S.LAWS])}
Чувствительность к сетке, Рпл = 200 атм, база: J колебательной границы и дебит на ней.

{table(['Замыкание','200 ячеек','400 ячеек','800 ячеек'],[[C.NAME[k]]+[f"{num(hm.J[(k,n)],3)} (q {num(hm.q[(k,n)],1)})" if (k,n) in hm.index else 'нет' for n in S.MESH] for k in S.LAWS])}
При Рпл = 200 атм на 800 ячейках критический J по замыканиям, у которых граница уточнена, лежит от {num(h200.J.min(),3)} ({h200.law[h200.J.idxmin()]}) до {num(h200.J.max(),3)} ({h200.law[h200.J.idxmax()]}).

### Штуцер 20 мм и вода 20 %

Сетка в таблицах и на картах: штуцер 20 мм {nb['choke20']} ячеек, вода 20 % {nb['water20']} ячеек. {('Не досчитано (нет перепроверки полным спектром или уточнения границ), в отчёт не вошло: '+'; '.join(undone)+'.') if undone else 'Все три сетки досчитаны.'}

{{{{fig:map_choke20|Карта устойчивости, штуцер 20 мм}}}}

{table(['Замыкание']+[f'Рпл {p:g}: касание / колебательная' for p in S.PRES['choke20']],[[C.NAME[k]]+[cell(fc,'choke20',k,nb['choke20'],p,'кас')+' / '+cell(fc,'choke20',k,nb['choke20'],p,'кол') for p in S.PRES['choke20']] for k in S.LAWS])}
{{{{fig:map_water20|Карта устойчивости, вода 20 %}}}}

{table(['Замыкание']+[f'Рпл {p:g}: касание / колебательная' for p in S.PRES['water20']],[[C.NAME[k]]+[cell(fc,'water20',k,nb['water20'],p,'кас')+' / '+cell(fc,'water20',k,nb['water20'],p,'кол') for p in S.PRES['water20']] for k in S.LAWS])}
Из {len(fc[fc.kind=='колебательная'])} колебательных границ на всех сетках {int(fc[fc.kind=='колебательная'].verified.sum())} подтверждены полным спектром при дебите на 2 % ниже и выше. Не уточнено: {len(fc[fc.kind=='не уточнена'])}.

## Прямой расчёт во времени

Неявный BDF2, импульс Рпл 0,01 атм на первые 600 с, не меньше одной поправки Ньютона на шаг, 168 ч. «Выход за пределы модели»: сработало одно из условий остановки (приток, вынос или наименьшая скорость в стволе неположительны, то есть нужен обратный ток; газосодержание дошло до 1; не сошлось обращение фазовых скоростей; устьевое давление выше 150 атм), какое именно, в рядах не записано; «вынос < 1 %»: дебит жидкости на устье упал ниже 1 % начального. Темп роста по ряду оценён по огибающей на участке, где отклонение меньше 0,3 атм. Выполнено расчётов: {len(t)}, не выполнено: {len(missing)}.

{'{{fig:time_b|Постановка (б), по обе стороны границы}}' if kb else ''}

{table(['Закон','Сетка','q₀','J','Шаг, с','Допуск','σ спектр, 1/ч','σ по ряду, 1/ч','T спектр / ряд, мин','Итог','Конец, ч','Размах за 6 ч, атм'],[[r.law,r.N,num(r.q,2),num(r.J,3),r.dt,'×0,01' if r.tol<1 else 'база',num(r.sigma_lin,4),num(r.sigma_time,4),num(r.period_lin,1)+' / '+num(r.period_time,1),RU.get(r.reason,r.reason),num(r.end,1),f'{r.tail6:.2e}'.replace('.',',')] for r in tb.itertuples()])}
{'{{fig:time_a|Постановка (а), ниже окна, внутри и выше}}' if ka else ''}

{table(['Закон','Сетка','q₀','J','σ спектр, 1/ч','σ по ряду, 1/ч','Итог','Конец, ч','q в конце','Рзаб в конце, атм'],[[r.law,r.N,num(r.q,2),num(r.J,3),num(r.sigma_lin,4),num(r.sigma_time,4),RU.get(r.reason,r.reason),num(r.end,1),num(r.q_end,2),num(r.pwf_end,2)] for r in ta.itertuples()])}
Знак σ по ряду совпал со знаком по спектру в {int(t.agree.sum())} из {len(t)} расчётов.
""")
    (HERE/'body.md').write_text(''.join(T),encoding='utf8')
    tail=(HERE/'conclusions.md').read_text(encoding='utf8') if (HERE/'conclusions.md').exists() else ''
    text=''.join(T)+tail
    import re
    rep=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'![{m[2]}](figures/{m[1]}.png)\n\n*{m[2]}*',text)
    git=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'*Рисунок «{m[2]}»: `figures/{m[1]}.png` в архиве и в PDF.*',text)
    (HERE/'report.md').write_text(rep,encoding='utf8');(HERE/'README.md').write_text(git,encoding='utf8')
    css='body{font-family:"DejaVu Sans",sans-serif;font-size:8.5pt;line-height:1.35}table{border-collapse:collapse;font-size:7pt;margin:6pt 0}td,th{border:.4pt solid #999;padding:1.5pt 3pt}img{max-width:100%}code{font-size:7.5pt}h1{font-size:15pt}h2{font-size:12pt}h3{font-size:10pt}@page{size:A4 landscape;margin:12mm}'
    (HERE/'style.css').write_text(css)
    subprocess.run(['pandoc','report.md','-f','gfm','-t','html','-s','--metadata','title=DynWell. Шаг 2. Критический PI','-c','style.css','-o','report.html'],cwd=HERE,check=True)
    from weasyprint import HTML
    HTML(str(HERE/'report.html')).write_pdf(str(HERE/'DynWell_Step2_Critical_PI.pdf'))
    print('report ok')
