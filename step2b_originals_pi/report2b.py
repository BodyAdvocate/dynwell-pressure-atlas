"""Отчёт шага 2b: оригиналы с картами режимов (I+MI, HK88-U, HK88-R) против адаптаций I* и HK*.
Числа берутся только из step2b_originals_pi/data и, для адаптаций, из step2_critical_pi/data."""
import json,subprocess,re
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import orig as O
import pi as S,report as R,compare as C,atlas as A
from report import num,table,cond,GREEN,ORANGE,RED

HERE=Path(__file__).resolve().parent;D2=HERE/'data';D1=HERE.parent/'step2_critical_pi'/'data';FIG=HERE/'figures'
ROWS=(5,80,6,85,81)                     # I*, I+MI, HK*, HK88-U, HK88-R
ORIG={5:'адаптация',80:'оригинал',6:'адаптация',85:'оригинал',81:'оригинал, округлённые коэффициенты'}
def dirof(k):return D2 if k>=80 else D1
def have(name,tag,k,n):return (dirof(k)/f'{name}_{tag}_{k}_{n}.csv').exists()
def load(name,tag,k,n):return pd.read_csv(dirof(k)/f'{name}_{tag}_{k}_{n}.csv')
R.load=load;R.FIG=FIG;R.RU['regime']='смена режима в ячейке'
RNAME={0:'пузырьковый',1:'пробковый',2:'перемешанный',3:'кольцевой'}
def done(tag,k,n):return have('fixedcrit',tag,k,n) and (n==200 or k<80 or have('verify',tag,k,n))
def best(tag,ks):
    ok=[n for n in S.MESH if all(done(tag,k,n) for k in ks)];return max(ok) if ok else None
def name(k):return C.NAME[k]


def fig_map(tag,n,ks):
    f,axs=plt.subplots(1,len(ks)+1,figsize=(3.7*(len(ks)+1),4.5),sharey=True)
    for ax,k in zip(axs,ks):
        full=load('vlp',tag,k,n).sort_values('q').reset_index(drop=True);st=load('stable',tag,k,n);p=load('path',tag,k,n)
        q=full.q.to_numpy();e=np.r_[q[0],.5*(q[1:]+q[:-1]),q[-1]]
        for i,r in enumerate(full.itertuples()):
            x=[e[i],e[i+1]]
            if isinstance(r.issue,str):ax.fill_between(x,S.SMIN,1/S.SMIN,color='#8c8c8c',lw=0);continue
            ax.fill_between(x,S.SMIN,1/S.SMIN,color=ORANGE,lw=0)
            if r.s_static>S.SMIN:ax.fill_between(x,1/r.s_static,1/S.SMIN,color=RED,lw=0)
            for w in st[st.q==r.q].itertuples():ax.fill_between(x,w.J_lo,w.J_hi,color=GREEN,lw=0)
        for pres,d in p.groupby('pres'):
            d=d[d.s>0];ax.plot(d.q,d.J,'k--',lw=.8);i=d.J.between(.03,60)
            if i.any():ax.text(d.q[i].iloc[-1],d.J[i].iloc[-1],f'{pres:g}',fontsize=6,va='bottom')
        v=full[full.issue.isna()];ax.plot([v.q[v.pwf.idxmin()]],[.013],'k^',ms=7)
        ax.set_yscale('log');ax.set_ylim(.01,100);ax.set_xscale('log');ax.set_xlim(6,200);ax.set_xticks([6,10,20,40,100,200]);ax.set_xticklabels(['6','10','20','40','100','200']);ax.set_title(f'{name(k)} ({ORIG[k].split(",")[0]})',fontsize=10);ax.grid(alpha=.25)
        ax.set_xlabel('Дебит жидкости, ст. м³/сут')
    ax=axs[-1];ax.axis('off')
    for c,t in ((GREEN,'устойчиво'),(ORANGE,'колебательная неустойчивость'),(RED,'апериодическая: IPR положе VLP'),('#8c8c8c','стационар с согласованными\nрежимами не найден')):ax.fill_between([],[],[],color=c,label=t)
    ax.plot([],[],'k--',lw=.8,label='путь при Рпл = const, атм');ax.plot([],[],'k^',label='минимум VLP');ax.legend(loc='center',fontsize=8.5,frameon=False)
    axs[0].set_ylabel('J, ст. м³/(сут·атм)')
    f.suptitle(f'Оригинал и адаптация: карта устойчивости в координатах дебит и J. {cond(tag,n)}.\nЛинейная IPR, линейный анализ; у оригиналов режимы закреплены за ячейками',fontsize=9.5)
    f.tight_layout();f.savefig(FIG/f'map_{tag}.png',dpi=130);plt.close(f)


def fig_time(t,keys,fname,title):
    f,axs=plt.subplots(len(keys)//2,2,figsize=(13,2.9*(len(keys)//2)),squeeze=False)
    for ax,key in zip(axs.ravel(),keys):
        d,m=S.tseries(key);r=t[t.key==key].iloc[0];ax.plot(d.hour,d.delta_p,lw=.7,color='#c0392b' if r.sigma_lin>0 else '#27ae60')
        ax.set_title(f"{m['law']}, {m['N']} ячеек, J = {num(m['J'],3)}, q₀ = {num(m['q'],2)}, Рпл = {num(m['pres'],1)} атм, шаг {m['dt']} с, {'свободная карта' if m['free'] else 'режимы закреплены'}\nσ спектр {num(r.sigma_lin,4)} 1/ч, σ по ряду {num(r.sigma_time,4)} 1/ч, итог: {R.RU.get(m['reason'],m['reason'])}{'' if m['reason']=='horizon' else ', '+num(m['end'],1)+' ч'}",fontsize=8)
        ax.set_xlabel('Время, ч');ax.set_ylabel('Рзаб − Рзаб₀, атм');ax.grid(alpha=.25)
    f.suptitle(title+'.\nШкалы у панелей разные: затухающие и растущие процессы показаны отдельно',fontsize=8.5);f.tight_layout();f.savefig(FIG/f'{fname}.png',dpi=130);plt.close(f)


def build():
    FIG.mkdir(exist_ok=True);T=[]
    fc=pd.concat([load('fixedcrit',t,k,n) for t in S.TAGS for k in ROWS for n in S.MESH if have('fixedcrit',t,k,n)],ignore_index=True)
    cov=[];iss={}
    for t in S.TAGS:
        for k in O.WELLS[t]:
            for n in S.MESH:
                if not have('vlp',t,k,n):continue
                v=load('vlp',t,k,n);b=v[v.issue.notna()];cov.append([cond(t).split(', глубина')[0],name(k),n,len(v),len(b),', '.join(f'{x:g}' for x in b.q) or '–'])
                for s,c in b.issue.value_counts().items():iss[s]=iss.get(s,0)+c
    ver=pd.concat([load('verify',t,k,n) for t in S.TAGS for k in O.WELLS[t] for n in S.MESH[1:] if have('verify',t,k,n)],ignore_index=True)
    vs=ver.groupby(['N','verdict']).size().unstack(fill_value=0)
    nb={t:best(t,O.WELLS[t]) for t in S.TAGS};undone=[f'{cond(t).split(", глубина")[0]}: {name(k)}, {n} ячеек' for t in S.TAGS for k in O.WELLS[t] for n in S.MESH if not done(t,k,n)]
    P=S.PRES['base'];rows8=[k for k in ROWS if done('base',k,800)]
    fig_map('base',800,[k for k in (5,80,6,85) if done('base',k,800)])
    for t in ('choke20','water20'):
        if nb[t]:fig_map(t,nb[t],[k for k in (5,80,6,85) if done(t,k,nb[t])])
    hm=fc[(fc.case=='base')&np.isclose(fc.pres,200)&(fc.kind=='колебательная')].sort_values('q').groupby(['k','N']).tail(1).set_index(['k','N'])
    lay=[]
    for k in (80,85):
        if not (D2/f'layout_base_{k}_800.csv').exists():continue
        l=pd.read_csv(D2/f'layout_base_{k}_800.csv')
        for q in (10,20,24,30,44,120):
            r=l[np.isclose(l.q,q)]
            if len(r):
                r=r.iloc[0];lay.append([name(k),q,r.n0,r.n1,r.n2,r.n3,str(r.front_depth_m).replace('.0','').replace(';','; ') if pd.notna(r.front_depth_m) else '–'])
    vo=pd.concat([load('vlp',t,k,n) for t in S.TAGS for k in O.WELLS[t] for n in S.MESH if have('vlp',t,k,n)],ignore_index=True);vo=vo[vo.issue.isna()];vo=vo.assign(err=(vo.s_static+vo.slope_fd).abs())
    tm=pd.read_csv(D2/'time.csv') if (D2/'time.csv').exists() else pd.DataFrame()
    o=fc[(fc.k>=80)&fc.get('J_half',pd.Series(np.nan,index=fc.index)).notna()]
    jh=f' Часть границ оригиналов ({len(o)} из {int(((fc.k>=80)&(fc.kind!="не уточнена")).sum())}) уточнена делением отрезка по дебиту с обходом дебитов без стационара; полуширина вилки по J у них не больше {num(o.J_half.max(),4)}.' if len(o) else ''
    T.append(f"""# Шаг 2b. Критический PI по оригинальным методикам с картами режимов

Дополнение к [шагу 2](../step2_critical_pi/README.md). Там критический коэффициент продуктивности посчитан для оригиналов Shi 2005 (S-ref, S-WG), Bhagwat и Ghajar 2014 (BG14), Nicklin и для наших адаптаций I\\* и HK\\*. Здесь то же самое сделано для оригиналов, у которых режим течения выбирается по карте авторов: **I+MI** (Ishii 1977 с картой Mishima и Ishii 1984), **HK88-U** (Hasan и Kabir 1988) и **HK88-R** (то же с округлёнными коэффициентами в СИ). Формулы и источники: [originals/README.md](../originals/README.md) и [published.py](../published.py).

Чем оригинал отличается от адаптации. В I\\* и HK\\* переходы между режимами сглажены нами по газосодержанию (20–30 % и 50–70 %). В оригиналах режим в каждой ячейке выбирается по карте авторов скачком. Поэтому:

* стационар ищется с режимами, закреплёнными за ячейками, и принимается, только если карта авторов даёт в каждой ячейке тот же режим;
* спектр считается при закреплённых режимах: он не видит движения границы между режимами по стволу. Это условный результат;
* расчёт во времени выполнен в двух вариантах: с закреплёнными режимами до первой смены режима в любой ячейке и со свободной картой, когда режим выбирается скачком на каждом шаге.

Метод, сетки, скважины и обозначения те же, что в шаге 2. Модель не валидирована по OLGA или скважинным данным, выводы на реальную скважину не переносятся. Hasan, Kabir и Sayarpour 2010 в расчёт не вошли: у обеих реконструкций (HK10-R, HK-swarm) при дебитах ниже 60 м³/сут обращение скоростей неоднозначно (проба на 200 ячейках, база), знак устойчивости там не ставится.

## Где оригинал не даёт стационара

Из {sum(r[3] for r in cov)} стационаров на всех сетках не найдено {sum(r[4] for r in cov)}: {', '.join(f'«{s}» {c}' for s,c in iss.items()) or 'нет'}. «no consistent branch» значит, что ни одна расстановка режимов по ячейкам не согласуется с картой авторов: какая-то ячейка стоит на границе режимов. Дебиты с пропусками меняются от сетки к сетке, то есть это свойство скачка в карте вместе с сеткой, а не скважины.

{table(['Скважина','Замыкание','Сетка','Узлов по дебиту','Без стационара','Дебиты без стационара, м³/сут'],cov)}
{('Не досчитано и в отчёт не вошло: '+'; '.join(undone)+'.') if undone else 'Все расчёты из плана шага выполнены.'}

Перепроверка устойчивых окон полным спектром (как в шаге 2):

{table(['Сетка']+list(vs.columns),[[n]+list(vs.loc[n]) for n in vs.index])}
## Постановка (а): рабочая точка сохранена, база, 800 ячеек

{{{{fig:map_base|Оригинал и адаптация, база, 800 ячеек}}}}

Окно устойчивости по J. «Нет» значит, что устойчивого J от 0,01 до 100 нет; «–» значит, что стационар при этом дебите не найден.

{table(['Замыкание','Вид','q = 20','q = 24','q = 30','q = 36'],[[name(k),ORIG[k]]+[(R.win('base',k,800,q) if not isinstance(load('vlp','base',k,800).set_index('q').issue.get(float(q)),str) else '–') for q in (20,24,30,36)] for k in rows8])}
## Постановка (б): пластовое давление постоянно, база, 800 ячеек

Минимальный J, при котором рабочая точка существует (касание IPR и VLP, найдено по самой кривой VLP). В скобках дебит касания.

{table(['Замыкание','Вид']+[f'Рпл {p:g}' for p in P],[[name(k),ORIG[k]]+[R.cell(fc,'base',k,800,p,'кас') for p in P] for k in rows8])}
Апериодическая граница по спектру при закреплённых режимах (только оригиналы). В гладкой модели она обязана совпасть с касанием. У оригиналов не совпадает: при закреплённых режимах наклон VLP другой, потому что граница режимов не сдвигается вместе с дебитом. Расхождение этих двух таблиц это мера условности спектра оригиналов.

{table(['Замыкание']+[f'Рпл {p:g}' for p in P],[[name(k)]+[R.cell(fc,'base',k,800,p,'апер') for p in P] for k in rows8 if k>=80])}
По {len(vo)} стационарам оригиналов на всех сетках наклон VLP по конечной разности (шаг 0,02 м³/сут) и наклон из якобиана при закреплённых режимах расходятся больше чем на 0,01 атм/(м³/сут) в {int((vo.err>.01).sum())} случаях, наибольшее расхождение {num(vo.err.max(),2)} атм/(м³/сут): шаг разности попадает на перескок границы режимов в соседнюю ячейку.

J колебательной границы: ниже него рабочая точка есть, но линейный анализ даёт рост. В скобках дебит и период на границе.

{table(['Замыкание','Вид']+[f'Рпл {p:g}' for p in P],[[name(k),ORIG[k]]+[R.cell(fc,'base',k,800,p,'кол') for p in P] for k in rows8])}
Чувствительность к сетке, Рпл = 200 атм: J колебательной границы (с наибольшим дебитом) и дебит на ней.

{table(['Замыкание','200 ячеек','400 ячеек','800 ячеек'],[[name(k)]+[f"{num(hm.J[(k,n)],3)} (q {num(hm.q[(k,n)],1)})" if (k,n) in hm.index else ('нет' if done('base',k,n) else 'не считано') for n in S.MESH] for k in ROWS])}
Режимы по стволу в стационаре, 800 ячеек: сколько ячеек в каждом режиме и на какой глубине от устья проходят границы режимов (снизу вверх).{jh}

{table(['Замыкание','q, м³/сут','пузырьковый','пробковый','перемешанный','кольцевой','Глубина границ, м'],lay)}
## Штуцер 20 мм и вода 20 %

""")
    for t,ttl in (('choke20','Штуцер 20 мм'),('water20','Вода 20 %')):
        if not nb[t]:T.append(f'{ttl}: не досчитано, в отчёт не вошло.\n\n');continue
        ks=[k for k in (5,80,6,85) if done(t,k,nb[t])]
        T.append(f"""{ttl}, {nb[t]} ячеек. В ячейке: J касания / J колебательной границы.

{{{{fig:map_{t}|Оригинал и адаптация, {ttl.lower()}}}}}

{table(['Замыкание','Вид']+[f'Рпл {p:g}' for p in S.PRES[t]],[[name(k),ORIG[k]]+[R.cell(fc,t,k,nb[t],p,'кас')+' / '+R.cell(fc,t,k,nb[t],p,'кол') for p in S.PRES[t]] for k in ks])}
Апериодическая граница при закреплённых режимах, оригиналы:

{table(['Замыкание']+[f'Рпл {p:g}' for p in S.PRES[t]],[[name(k)]+[R.cell(fc,t,k,nb[t],p,'апер') for p in S.PRES[t]] for k in ks if k>=80])}
""")
    if len(tm):
        keys=[]
        for k in (80,85):
            for side,free in (('lo',False),('lo',True),('hi',False),('hi',True)):
                r=tm[(tm.k==k)&(tm.N==800)&(tm.dt==20)&(tm.tol==1)&(tm.free==free)&tm.key.str.contains(f'_{side}')]
                if len(r):keys.append(r.key.iloc[0])
        keys=keys[:len(keys)//2*2]
        if keys:fig_time(tm,keys,'time','Оригиналы во времени: J на 10 % ниже и выше колебательной границы, закреплённые режимы и свободная карта. '+cond('base'))
        T.append(f"""## Прямой расчёт во времени

База, J на 10 % ниже и на 10 % выше колебательной границы, 168 ч, импульс Рпл 0,01 атм на первые 600 с. «Закреплены»: режимы ячеек как в стационаре, расчёт останавливается при первой смене режима в любой ячейке. «Свободная карта»: режим выбирается по карте авторов на каждом шаге, в последней колонке число смен режима в ячейках за расчёт. Номера режимов в колонке «Итог»: 0 пузырьковый, 1 пробковый, 2 перемешанный, 3 кольцевой. «Лимит счёта»: расчёт остановлен по времени счёта ({O.BUDGET:g} с), режим к этому моменту не определён. Выполнено расчётов: {len(tm)}.

{'{{fig:time|Оригиналы во времени}}' if keys else ''}

{table(['Закон','Сетка','q₀','J','Рпл','Шаг, с','Допуск','Режимы','σ спектр, 1/ч','σ по ряду, 1/ч','Итог','Конец, ч','Наиб. отклонение Рзаб, атм','Размах за 6 ч, атм','q в конце','Смен режима'],[[r.law,r.N,num(r.q,2),num(r.J,3),num(r.pres,0),r.dt,'×0,01' if r.tol<1 else 'база','свободная карта' if r.free else 'закреплены',num(r.sigma_lin,4),num(r.sigma_time,4),R.RU.get(r.reason,r.reason)+(f' ({r.info})' if isinstance(r.info,str) and r.info else ''),num(r.end,1),f'{r.maxdp:.2e}'.replace('.',','),f'{r.tail6:.2e}'.replace('.',','),num(r.q_end,2),int(r.cross)] for r in tm.itertuples()])}
""")
    (HERE/'body.md').write_text(''.join(T),encoding='utf8')
    tail=(HERE/'conclusions.md').read_text(encoding='utf8') if (HERE/'conclusions.md').exists() else ''
    text=''.join(T)+tail
    rep=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'![{m[2]}](figures/{m[1]}.png)\n\n*{m[2]}*',text)
    git=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'*Рисунок «{m[2]}»: `figures/{m[1]}.png` в архиве и в PDF.*',text)
    (HERE/'report.md').write_text(rep,encoding='utf8');(HERE/'README.md').write_text(git,encoding='utf8')
    (HERE/'style.css').write_text('body{font-family:"DejaVu Sans",sans-serif;font-size:8.5pt;line-height:1.35}table{border-collapse:collapse;font-size:7pt;margin:6pt 0}td,th{border:.4pt solid #999;padding:1.5pt 3pt}img{max-width:100%}code{font-size:7.5pt}h1{font-size:15pt}h2{font-size:12pt}h3{font-size:10pt}@page{size:A4 landscape;margin:12mm}')
    subprocess.run(['pandoc','report.md','-f','gfm','-t','html','-s','--metadata','title=DynWell. Шаг 2b. Критический PI по оригиналам','-c','style.css','-o','report.html'],cwd=HERE,check=True)
    from weasyprint import HTML
    HTML(str(HERE/'report.html')).write_pdf(str(HERE/'DynWell_Step2b_Originals_PI.pdf'))
    print('report ok')
