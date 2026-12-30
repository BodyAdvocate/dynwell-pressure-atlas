"""Отчёт шага 3: рисунки VLP по семействам с зонами устойчивости, точки с профилями по стволу, README, PDF.
Числа берутся только из step3_vlp_families/data и (для base, choke20, water20) из step2_critical_pi/data."""
import json,subprocess,re
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import vlp as V
import pi as S,compare as C,atlas as A
from report import num,table,cond

HERE=Path(__file__).resolve().parent;D=HERE/'data';FIG=HERE/'figures'
plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
ZC={'any':'#1f8a4c','some':'#e08a1e','none':'#c0392b'}
ZT={'any':'устойчиво при любом J от 0,01 до 100','some':'устойчиво только в окне по J','none':'неустойчиво при любом J'}
PAL=['#3b4cc0','#2a9d8f','#e07b39','#b5179e','#7a5c00']
COL={'gor':0,'water':1,'tubing':2,'choke':3}
RU={'horizon':'дошёл до конца','outside':'выход за пределы модели (обратный ток)','newton':'нет сходимости Ньютона','вынос < 1 %':'вынос жидкости < 1 %','лимит счёта':'остановлен по лимиту счёта'}
def level(fam,tag):return A.CASES[tag][COL[fam]]
def base_text():
    r,w,d,c=A.BASE;return f'База: ГФ {r:g} м³/м³, вода {w:g} %, НКТ {d:g} мм, штуцер {c:g} мм, глубина 2500 м'


def pieces(z,col):
    """Ломаная VLP, разрезанная на куски с одинаковым значением col. Граница куска в середине между узлами."""
    q=z.q.to_numpy();p=z.pwf.to_numpy();v=z[col].to_numpy();out=[];xs=[q[0]];ys=[p[0]]
    for i in range(1,len(q)):
        if v[i]!=v[i-1]:
            xm,ym=.5*(q[i]+q[i-1]),.5*(p[i]+p[i-1]);xs.append(xm);ys.append(ym);out.append((v[i-1],xs,ys));xs=[xm];ys=[ym]
        xs.append(q[i]);ys.append(p[i])
    out.append((v[-1],xs,ys));return out


def spread(ys,gap):
    """Раздвинуть подписи по вертикали, чтобы не налезали."""
    o=np.argsort(ys);y=np.array(ys,float)[o]
    for i in range(1,len(y)):y[i]=max(y[i],y[i-1]+gap)
    y-=(y-np.array(ys,float)[o]).mean();r=np.empty_like(y);r[o]=y;return r


def fig_family(n,mode,Z,mins):
    f,axs=plt.subplots(2,2,figsize=(13.5,9.6))
    for ax,(fam,ttl) in zip(axs.ravel(),V.FAMILY.items()):
        tags=[t for t in A.GROUP[fam] if (t,n) in Z];ends=[]
        for ci,t in enumerate(tags):
            z=Z[(t,n)];z=z[z.q<=200.5];col='#111111' if t=='base' else PAL[[x for x in A.GROUP[fam] if x!='base'].index(t)]
            if mode=='zones':
                for v,xs,ys in pieces(z,'zone'):
                    if v=='none':ax.plot(xs,ys,color=ZC[v],lw=7,alpha=.13,solid_capstyle='butt')
                    ax.plot(xs,ys,color=ZC[v],lw=2.3 if v!='none' else 1.7,ls='-' if v!='none' else (0,(4,2.2)),solid_capstyle='butt')
            else:
                for v,xs,ys in pieces(z,'stable_J1'):
                    if not v:ax.plot(xs,ys,color=col,lw=7,alpha=.14,solid_capstyle='butt')
                    ax.plot(xs,ys,color=col,lw=2.3 if v else 1.7,ls='-' if v else (0,(4,2.2)),solid_capstyle='butt')
                for tr in V.transitions(z,'stable_J1'):
                    ax.plot([tr['q']],[np.interp(tr['q'],z.q,z.pwf)],'o',ms=5,mfc='white',mec=col,mew=1.4,zorder=5)
            if mins.get((t,n)):ax.plot(*mins[(t,n)],'^',ms=7,color='k' if mode=='zones' else col,mec='white',mew=.7,zorder=6)
            ends.append((z.q.iat[-1],z.pwf.iat[-1],f'{level(fam,t):g}',col))
        if ends:
            lo,hi=ax.get_ylim();ys=spread([e[1] for e in ends],.035*(hi-lo));xmax=max(e[0] for e in ends)
            for (x,y,s,c),yy in zip(ends,ys):ax.annotate(s,(x,y),xytext=(xmax*1.035,yy),fontsize=9.5,color='k' if mode=='zones' else c,va='center',fontweight='bold',
                arrowprops=dict(arrowstyle='-',color='#999',lw=.6,shrinkA=0,shrinkB=2))
            ax.set_xlim(0,xmax*1.13)
        ax.set_title(ttl,fontsize=11,loc='left',fontweight='bold');ax.set_xlabel('Дебит жидкости, ст. м³/сут');ax.set_ylabel('Забойное давление, атм');ax.grid(alpha=.22)
    if mode=='zones':
        h=[Line2D([],[],color=ZC['any'],lw=2.3,label=ZT['any']),Line2D([],[],color=ZC['some'],lw=2.3,label=ZT['some']),
           Line2D([],[],color=ZC['none'],lw=1.7,ls=(0,(4,2.2)),label=ZT['none']),Line2D([],[],marker='^',color='k',ls='',ms=7,label='минимум VLP')]
        head='VLP по семействам: где стационар устойчив. Цвет: зона устойчивости, число у кривой: значение параметра семейства'
    else:
        h=[Line2D([],[],color='#555',lw=2.3,label='устойчиво при J = 1'),Line2D([],[],color='#555',lw=1.7,ls=(0,(4,2.2)),label='неустойчиво при J = 1'),
           Line2D([],[],marker='o',mfc='white',mec='#555',ls='',ms=5,label='граница устойчивости при J = 1'),Line2D([],[],marker='^',color='#555',ls='',ms=7,label='минимум VLP')]
        head='VLP по семействам при J = 1 ст. м³/(сут·атм): сплошная линия устойчиво, пунктир неустойчиво. Цвет и число у кривой: значение параметра семейства'
    f.legend(handles=h,loc='lower center',ncol=4,fontsize=9.5,frameon=False)
    f.suptitle(f'{head}\n{base_text()}; в каждом семействе меняется один параметр\n'
               f"(база: кривые с подписями {A.BASE[0]:g}, {A.BASE[1]:g}, {A.BASE[2]:g}, {A.BASE[3]:g}{', чёрные' if mode!='zones' else ''}). Показаны дебиты до 200 м³/сут. Замыкание BG14 (Bhagwat и Ghajar 2014), линейная IPR, сетка {n} ячеек,\n"
               'линейный анализ устойчивости стационара, шаг по дебиту 1 м³/сут до 40 и 4 м³/сут до 100',fontsize=9.3)
    f.tight_layout(rect=(0,.035,1,.92))
    for ext in ('png','svg'):f.savefig(FIG/f'families_{mode}.{ext}',dpi=140)
    plt.close(f)


def fig_profiles(keys,z,name):
    rows=len(keys);f,axs=plt.subplots(rows,4,figsize=(17,3.7*rows),squeeze=False,gridspec_kw=dict(width_ratios=[1.05,1.25,1.25,1.15]))
    cm=plt.get_cmap('Reds');sm=None
    for r,key in enumerate(keys):
        d,m,hh,P,Lq=V.prof(key);n=m['N'];x=(np.arange(n)+.5)*A.H/n;ax=axs[r,0]
        for v,xs,ys in pieces(z,'stable_J1'):ax.plot(xs,ys,color='#444',lw=2 if v else 1.4,ls='-' if v else (0,(4,2.2)))
        qq=np.array([0,m['q']*1.8]);ax.plot(qq,m['pres']-qq/m['J'],color='#2a6fdb',lw=1,label=f"IPR: Рпл {num(m['pres'],1)} атм, J = {m['J']:g}")
        ax.plot([m['q']],[m['pwf0']],'o',ms=9,color='#d62728',mec='white',zorder=6)
        ax.set_xlim(0,150);ax.set_ylim(z.pwf.min()-6,z.pwf.max()+4);ax.set_xlabel('Дебит жидкости, ст. м³/сут');ax.set_ylabel('Забойное давление, атм');ax.grid(alpha=.22);ax.legend(fontsize=7.5,frameon=False,loc='upper right')
        ax.set_title(f"Точка: q₀ = {num(m['q'],1)} м³/сут, Рзаб₀ = {num(m['pwf0'],1)} атм",fontsize=9,loc='left')
        idx=np.unique(np.linspace(0,len(hh)-1,min(len(hh),85)).astype(int));tmax=max(hh[-1],1e-9)
        for ax,Y,lab,lim in ((axs[r,1],Lq,'Доля жидкости, д. ед.',(0,1.02)),(axs[r,2],P,'Давление, атм',None)):
            for j in idx:ax.plot(x,Y[j],color=cm(.18+.82*hh[j]/tmax),lw=.9)
            ax.plot(x,Y[0],color='k',lw=1.1,ls=':',label='начало (стационар)');ax.set_xlabel('Расстояние от забоя, м');ax.set_ylabel(lab);ax.grid(alpha=.22)
            if lim:ax.set_ylim(*lim)
            ax.legend(fontsize=7.5,frameon=False,loc='lower left' if lim else 'upper right')
            sm=plt.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list('r',cm(np.linspace(.18,1,64))),norm=plt.Normalize(0,tmax));cb=f.colorbar(sm,ax=ax,pad=.015,fraction=.045);cb.set_label('Время, ч',fontsize=8)
        axs[r,1].set_title(f"Профили каждые {m['snap']/3600:g} ч, всего {len(hh)}, показано {len(idx)}",fontsize=9,loc='left')
        axs[r,2].set_title(f"Итог: {RU.get(m['reason'],m['reason'])}, {num(m['end'],1)} ч",fontsize=9,loc='left')
        ax=axs[r,3];ax.plot(d.hour,d.qin,color='#1f77b4',lw=.9,label='приток на забое');ax.plot(d.hour,d.qout,color='#d62728',lw=.9,label='вынос жидкости на устье')
        ax.set_xlabel('Время, ч');ax.set_ylabel('Дебит жидкости, ст. м³/сут');ax.grid(alpha=.22);ax.legend(fontsize=7.5,frameon=False);ax.ticklabel_format(useOffset=False,style='plain')
        ax.set_title(f"Размах выноса за расчёт: {num(float(d.qout.max()-d.qout.min()),3)} м³/сут",fontsize=9,loc='left')
    m=V.prof(keys[0])[1]
    f.suptitle(f"Точка на VLP и что происходит по стволу во времени. {cond(m['case'],m['N'])}, BG14, линейная IPR, J = {m['J']:g}, шаг {m['dt']} с, возмущение Рпл 0,01 атм на 600 с.\n"
               'Слева VLP (сплошная: устойчиво при J = 1, пунктир: неустойчиво) и рабочая точка. Шкалы времени и дебита в строках разные: затухающий и растущий процессы показаны отдельно',fontsize=9.5)
    f.tight_layout(rect=(0,0,1,.93 if rows>1 else .88));f.savefig(FIG/f'{name}.png',dpi=125);plt.close(f)


def fmt(tr,z,col,frm,to,lowtxt):
    """Граница по дебиту: середина интервала между узлами и полуширина. Звёздочка: переходов такого вида больше одного."""
    t=[x for x in tr if x['frm']==frm and x['to']==to]
    if not t and lowtxt:return lowtxt,np.nan
    if not t:
        v=z[col].iat[0];return (f'< {z.q.iat[0]:g}' if v!=frm else 'нет до '+f'{z.q.iat[-1]:g}'),np.nan
    x=max(t,key=lambda x:x['q']);return f"{num(x['q'],1)} ± {num(x['half'],1)}"+('*' if len(t)>1 else ''),x['q']


def build(nfig=400):
    FIG.mkdir(exist_ok=True);T=[];Z={};mins={};rows=[];undone=[]
    cf=D/'vlp_min.json';cache=json.loads(cf.read_text()) if cf.exists() else {}      # минимум VLP считается один раз
    for t in V.TAGS:
        for n in V.MESH:
            if not V.done(t,V.LAW,n):undone.append(f'{cond(t).split(", глубина")[0]}, {n} ячеек');continue
            z=V.zones(t,V.LAW,n);Z[(t,n)]=z
            sk=V.skipped(t,V.LAW,n);part='в окне нет' if len(sk) else ''
            ck=f'{t}|{n}'
            if ck not in cache:
                try:cache[ck]=V.vmin(t,V.LAW,n,mins[(t,400)][0] if len(sk) and (t,400) in mins else None) if not len(sk) or (t,400) in mins else None
                except (ArithmeticError,ValueError,RuntimeError):cache[ck]=None
                cf.write_text(json.dumps(cache))
            m=cache[ck]
            if m:mins[(t,n)]=tuple(m)
            tz=V.transitions(z,'zone',sk);tj=V.transitions(z,'stable_J1',sk)
            a=fmt(tz,z,'zone','none','some',part);b=fmt(tz,z,'zone','some','any',part);c=fmt(tj,z,'stable_J1',False,True,part)
            kind='–'
            if np.isfinite(c[1]):
                u=z[z.q<c[1]].iloc[-1];kind='окна нет' if u.zone=='none' else ('апериодическая' if u.J_hi<1 else 'колебательная')
            v=V.load('vlp',t,V.LAW,n);bad=v[v.issue.notna()&(v.issue!='')]
            rows.append(dict(case=t,N=n,q_first=z.q.iat[0],q_last=z.q.iat[-1],nodes=len(v),no_steady=len(bad),no_steady_q=';'.join(f'{x:g}' for x in bad.q),
                q_min=m[0] if m else np.nan,p_min=m[1] if m else np.nan,none_some=a[0],some_any=b[0],J1=c[0],J1_kind=kind,q_none_some=a[1],q_some_any=b[1],q_J1=c[1],
                n_zone_changes=len(tz),n_J1_changes=len(tj),part=len(sk)>0))
    ver=[V.load('verify',t,V.LAW,n).assign(N=n) for t in V.TAGS for n in V.MESH[1:] if t not in V.OLD and V.have('verify',t,V.LAW,n)]
    vs=pd.concat(ver,ignore_index=True).groupby(['N','verdict']).size().unstack(fill_value=0);jump=[]
    for t in V.TAGS:
        r=[cond(t).split(', глубина')[0]]
        for q in (20.,30.,60.,120.):
            ck=f'jump|{t}|{q:g}'
            if ck not in cache:
                try:cache[ck]=int(np.sum(np.asarray(C.steady(V.LAW,400,q,t)[1][-4])>0))
                except (ArithmeticError,ValueError,RuntimeError):cache[ck]=-1
            c=cache[ck];r.append('–' if c<0 else (f'{c*A.H/400:.0f} м' if c else 'нет'))
        cf.write_text(json.dumps(cache))
        jump.append(r)
    B=pd.DataFrame(rows);B.to_csv(D/'bounds.csv',index=False);pd.concat(Z.values(),ignore_index=True).to_csv(D/'zones_all.csv',index=False)
    if not all((t,nfig) in Z for t in V.TAGS):raise SystemExit(f'сетка {nfig} досчитана не для всех наборов')
    fig_family(nfig,'zones',Z,mins);fig_family(nfig,'J1',Z,mins);Bi=B.set_index(['case','N'])
    def row(fam,t,n):
        r=Bi.loc[(t,n)];z=Z[(t,n)];w=z[np.isclose(z.q,30)]
        win=('–' if not len(w) else ('нет' if w.zone.iat[0]=='none' else f"{'< 0,01' if w.J_lo.iat[0]<=.0101 else num(w.J_lo.iat[0],3)} … {'> 100' if w.J_hi.iat[0]>=99.9 else num(w.J_hi.iat[0],3)}"))
        return [V.FAMILY[fam].split(',')[0],f'{level(fam,t):g}',f"{num(r.q_min,1)} / {num(r.p_min,1)}" if np.isfinite(r.q_min) else 'за сеткой',r.none_some,r.some_any,r.J1,r.J1_kind,win]
    T.append(f"""# Шаг 3. VLP по семействам с зонами устойчивости

Четыре семейства кривых VLP (забойное давление от дебита жидкости): по газовому фактору, обводнённости, диаметру НКТ и диаметру штуцера. {base_text()}; в каждом семействе меняется один параметр, всего {len(V.TAGS)} наборов. На каждой кривой отмечено, где стационарный режим устойчив.

Замыкание: **BG14** (Bhagwat и Ghajar 2014, оригинал без карты режимов, гладкий). IPR линейная: q = J·(Рпл − Рзаб). Метод тот же, что в [шаге 2](../step2_critical_pi/README.md): в каждой точке VLP находятся все J, при которых стационар теряет устойчивость, и каждое окно между ними проверяется спектром; на 400 и 800 ячейках каждое устойчивое окно перепроверено полным спектром. Карты BG14 для базы, штуцера 20 мм и воды 20 % взяты из шага 2. Для 13 новых наборов на 200 и 400 ячейках посчитана вся кривая, а на 800 ячейках только окна около границ, найденных на 400 ячейках (по три узла по дебиту в каждую сторону): этого хватает для проверки положения границ, но смену зоны вдали от них сетка 800 не увидит.

Устойчивость точки VLP зависит от J, поэтому раскраска сделана двумя способами:

* **три зоны**: устойчиво при любом J от 0,01 до 100 ст. м³/(сут·атм); устойчиво только в окне по J; неустойчиво при любом J;
* **J = 1**: устойчиво или нет при одном заданном J. Пластовое давление при этом своё в каждой точке: Рпл = Рзаб + q/J.

Это линейный анализ устойчивости стационара в численной модели DynWell. Модель не сверена с OLGA и скважинными данными, на реальную скважину выводы не переносятся. Что происходит после потери устойчивости, линейный анализ не говорит; для трёх точек базы это показано прямым расчётом ниже.

{('**Не досчитано и в отчёт не вошло:** '+'; '.join(undone)+'.') if undone else 'Все расчёты из плана шага выполнены.'} Рисунки построены на сетке {nfig} ячеек.

## Три зоны устойчивости

{{{{fig:families_zones|VLP по семействам, три зоны устойчивости, сетка {nfig} ячеек}}}}

## Устойчивость при J = 1

{{{{fig:families_J1|VLP по семействам, устойчивость при J = 1, сетка {nfig} ячеек}}}}

## Границы зон, сетка {nfig} ячеек

Граница указана как середина интервала между соседними узлами по дебиту и его полуширина (шаг по дебиту 1 м³/сут до 40, 4 м³/сут до 100, дальше 20 и крупнее). «< 4» значит, что зона начинается левее первого посчитанного дебита. Звёздочка: переходов такого вида больше одного, показан самый правый. «Что левее границы при J = 1»: «колебательная» значит, что левее J = 1 оказывается ниже окна устойчивости (растут колебания); «апериодическая» значит, что J = 1 выше окна (IPR положе VLP, рабочая точка уходит); «окна нет» значит, что левее устойчивого J нет вообще. Последняя колонка: окно устойчивости по J при q = 30 м³/сут.

{table(['Семейство','Значение','Минимум VLP: q, м³/сут / Рзаб, атм','Левее неустойчиво при любом J, q','Правее устойчиво при любом J, q','Граница при J = 1, q','Что левее границы при J = 1','Окно J при q = 30'],[row(f,t,nfig) for f in V.FAMILY for t in A.GROUP[f]])}
## Чувствительность к сетке

Те же три границы на сетках 200 / 400 / 800 ячеек («не считано», если расчёт на этой сетке не выполнен; «в окне нет», если на 800 ячейках в посчитанном окне граница не найдена).

{table(['Набор','Левее неустойчиво при любом J','Правее устойчиво при любом J','Граница при J = 1','Минимум VLP, q'],[[cond(t).split(', глубина')[0]]+[' / '.join(str(Bi.loc[(t,n)][c]) if (t,n) in Bi.index else 'не считано' for n in V.MESH) for c in ('none_some','some_any','J1')]+[' / '.join(num(Bi.loc[(t,n)].q_min,1) if (t,n) in Bi.index else 'не считано' for n in V.MESH)] for t in V.TAGS])}
Перепроверка устойчивых окон полным спектром на 400 и 800 ячейках (13 новых наборов): сколько окон, заявленных быстрой проверкой по 32 модам, подтверждено и сколько снято.

{table(['Сетка']+list(vs.columns),[[n]+list(vs.loc[n]) for n in vs.index])}
Скачок в самой формуле BG14. В скорости дрейфа у авторов есть множитель по вязкости жидкости, который включается скачком при 10 сП. В стволе это даёт излом профиля доли жидкости там, где нефть остывает и дегазируется до 10 сП. Таблица: на каком расстоянии от устья стоит этот скачок в стационаре (сетка 400 ячеек; «нет» значит, что вязкость по всему стволу ниже 10 сП). Спектр считается при скачке, закреплённом за ячейкой.

{table(['Набор','q = 20','q = 30','q = 60','q = 120'],jump)}
Дебиты, при которых стационар не найден (выход за пределы модели: устьевое давление выше 150 атм или нет решения): {'; '.join(f"{cond(r.case).split(', глубина')[0]}, {r.N} ячеек: {r.no_steady_q}" for r in B.itertuples() if r.no_steady) or 'нет'}.

""")
    if (D/'prof.csv').exists():
        tm=pd.read_csv(D/'prof.csv');z=Z[('base',400)]
        keys=[k for k in ('base_A_400','base_B_400','base_C_400') if (D/f'prof_{k}.npz').exists()]
        if keys:fig_profiles(keys,z,'profiles')
        T.append(f"""## Точка на VLP и профили по стволу во времени

База, J = 1. Три точки: A далеко справа от границы (q = 60), B на 2 м³/сут правее границы устойчивости при J = 1, C на 2 м³/сут левее. Расчёт 168 ч, возмущение Рпл 0,01 атм на первые 600 с. В модели нефть и вода движутся вместе, без проскальзывания между собой, поэтому доля воды в жидкости по стволу не меняется и отдельным профилем не показана. Выполнено расчётов: {len(tm)}.

{'{{fig:profiles|Точки A, B, C на VLP базы и профили по стволу во времени}}' if keys else ''}

{table(['Точка','Сетка','q₀','Рпл, атм','Шаг, с','Допуск','σ спектр, 1/ч','σ по ряду, 1/ч','Период, мин (спектр / ряд)','Итог','Конец, ч','Наиб. отклонение Рзаб, атм','Размах Рзаб за последние 6 ч, атм','Приток / вынос в конце','Доля жидкости на устье: начало / конец','Мин. доля жидкости'],[[r.key.split('_')[1],r.N,num(r.q,1),num(r.pres,1),r.dt,'×0,01' if r.tol<1 else 'база',num(r.sigma_lin,4),num(r.sigma_obs,4)+('' if r.reason=='horizon' else ' (подгонка)'),f'{num(r.period_lin,0)} / {num(r.period_obs,0)}',RU.get(r.reason,r.reason),num(r.end,1),f'{r.maxdp:.2e}'.replace('.',','),f'{r.tail6:.2e}'.replace('.',','),f'{num(r.qin_end,2)} / {num(r.q_end,2)}',f'{num(r.liq_top_0,3)} / {num(r.liq_top_end,3)}',num(r.liq_min,3)] for r in tm.itertuples()])}
""")
    (HERE/'body.md').write_text(''.join(T),encoding='utf8')
    tail=(HERE/'conclusions.md').read_text(encoding='utf8') if (HERE/'conclusions.md').exists() else ''
    text=''.join(T)+tail
    rep=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'![{m[2]}](figures/{m[1]}.png)\n\n*{m[2]}*',text)
    git=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'*Рисунок «{m[2]}»: `figures/{m[1]}.png` в архиве и в PDF.*',text)
    (HERE/'report.md').write_text(rep,encoding='utf8');(HERE/'README.md').write_text(git,encoding='utf8')
    (HERE/'style.css').write_text('body{font-family:"DejaVu Sans",sans-serif;font-size:8.5pt;line-height:1.35}table{border-collapse:collapse;font-size:7pt;margin:6pt 0}td,th{border:.4pt solid #999;padding:1.5pt 3pt}img{max-width:100%;max-height:158mm;display:block;margin:0 auto}table{width:100%}h2{page-break-after:avoid}p{orphans:3}code{font-size:7.5pt}h1{font-size:15pt}h2{font-size:12pt}h3{font-size:10pt}@page{size:A4 landscape;margin:12mm}')
    subprocess.run(['pandoc','report.md','-f','gfm','-t','html','-s','--metadata','title=DynWell. Шаг 3. VLP по семействам с зонами устойчивости','-c','style.css','-o','report.html'],cwd=HERE,check=True)
    from weasyprint import HTML
    HTML(str(HERE/'report.html')).write_pdf(str(HERE/'DynWell_Step3_VLP_Families.pdf'))
    print('report ok, сетка рисунков',nfig)
