"""Шаг 3, лист одного замыкания: семейства VLP, размах забойного давления на неустойчивом участке, профили по стволу.

Запуск из корня репозитория (пример для S-ref, код 30):
    python step3_vlp_families/vlp.py map --jobs 4 --laws 30 --mesh 200,400      # карты, если ещё не посчитаны
    python step3_vlp_families/single.py time --law 30 --jobs 4                  # расчёты во времени, около 15 минут на 4 ядрах
    python step3_vlp_families/single.py report --law 30 --jobs 4                # сводка, рисунки, SINGLE_<код>.md, PDF
Код vlp.py, report3.py, spread.py и шагов 2, 2b не меняется, только импортируется. Новые файлы: data/single_<код>/ (ряды и профили),
data/single_<код>_*.csv, figures/single_<код>_*.png.

Что считается. Для каждого из 16 наборов на кривой VLP берутся узлы, где стационар при J = 1 неустойчив (до четырёх на главном
участке и до трёх на втором), и из каждого запускается расчёт во времени: Рпл = Рзаб0 + q0/J, возмущение Рпл 0,01 атм на 600 с,
168 ч, BDF2 с поправкой Ньютона на каждом шаге. По ряду Рзаб определяется исход и размах:
  cycle      установившиеся пульсации: последние 20 полных циклов совпадают по периоду, размаху и среднему в пределах 1 %;
  unsettled  колебания есть, но 20 последних циклов в 1 % не укладываются (или циклов меньше 20);
  shift      режим ушёл в другую рабочую точку и там успокоился;
  same       вернулся в исходную точку (расхождение со спектром);
  stop       расчёт остановлен: вынос жидкости < 1 %, выход за пределы модели или нет сходимости Ньютона.
P5 и P95 для cycle и unsettled берутся по 20 последним циклам (или по последним 24 ч), для stop по всему ряду до остановки.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import json,re,subprocess,argparse
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import vlp as V
import report3 as R
import pi as S,compare as C,atlas as A
from report import num,table,cond

HERE=Path(__file__).resolve().parent;D=HERE/'data';FIG=HERE/'figures'
NF=400;J=1.;HOURS=168
NOFV={30:35}                             # S-ref -> S-noF: тот же Shi без скоростного перехода Fv
KIND={'dead':'фонтан прекратился','cycle':'установившиеся пульсации','unsettled':'колебания не установились','shift':'ушёл в другую рабочую точку','same':'вернулся в исходную точку','stop':'расчёт остановлен'}
ZT={'any':'устойчиво при любом PI (проверено от 0,01 до 100)','some':'устойчиво только при PI в окне (подпись: окно в начале участка)','none':'неустойчиво при любом PI'}
def name(k):return C.NAME[k]
def short(t):return cond(t).split(', глубина')[0]
def TD(k):return D/f'single_{k}'


def picks(z):
    """Узлы по дебиту на участках, неустойчивых при J = 1: на участке из трёх и более узлов до четырёх (1/4, 1/2, 3/4 и последний), иначе средний."""
    q=z.q.to_numpy();s=z.stable_J1.to_numpy();out=[];i=0
    while i<len(q):
        if not s[i]:
            j=i
            while j+1<len(q) and not s[j+1]:j+=1
            u=q[i:j+1];idx=sorted({int(round(f*(len(u)-1))) for f in (.25,.5,.75,1.)}) if len(u)>=3 else [len(u)//2]
            out+=[float(u[x]) for x in idx];i=j+1
        else:i+=1
    return out


def abc(k):
    """Точки базы для профилей: A далеко справа, B и C на 1,5...2,5 м3/сут правее и левее границы при J = 1."""
    z=V.zones('base',k,NF);tr=[x for x in V.transitions(z,'stable_J1') if not x['frm'] and x['to']]
    if not tr:return {}
    qb=tr[0]['q'];return dict(A=60.,B=float(np.ceil(qb+1.5)),C=float(np.floor(qb-1.5)))


def check_points(k):
    """Точки, которые повторяются на 800 ячейках, с шагом 10 с и с допуском Ньютона x0,01: B и C базы и одна точка второй неустойчивой зоны (если она есть)."""
    out=[('base',q) for nm,q in abc(k).items() if nm!='A']
    for t in V.TAGS:
        z=V.zones(t,k,NF);tr=[x for x in V.transitions(z,'stable_J1') if not x['frm'] and x['to']];p=[q for q in picks(z) if tr and q>tr[0]['q']]
        if p:out.append((t,p[min(1,len(p)-1)]));break
    return out


def jobs(k):
    out={}
    for t in V.TAGS:
        for q in picks(V.zones(t,k,NF)):out[f'{t}_q{q:g}_{NF}']=(k,NF,t,q,J,20,HOURS,1.,3600)
    for nm,q in abc(k).items():out[f'base_q{q:g}_{NF}']=(k,NF,'base',q,J,20,HOURS,1.,3600)
    for t,q in check_points(k):
        out[f'{t}_q{q:g}_800']=(k,800,t,q,J,20,HOURS,1.,3600);out[f'{t}_q{q:g}_{NF}_dt10']=(k,NF,t,q,J,10,HOURS,1.,3600);out[f'{t}_q{q:g}_{NF}_tol']=(k,NF,t,q,J,20,HOURS,.01,3600)
    return [(key,*v) for key,v in out.items()]


LONG=720

def long_jobs(k):
    """Расчёты, где за 168 ч колебания не установились, повторяются на 720 ч (тот же шаг и допуск, снимки профилей каждые 4 ч)."""
    f=D/f'single_{k}_time.csv'
    if not f.exists():return []
    t=pd.read_csv(f);t=t[(t.kind=='unsettled')&(t.N==NF)&(t.dt==20)&(t.tol==1)&~t.key.str.endswith(f'_h{LONG}')]
    return [(f'{r.key}_h{LONG}',k,NF,r.case,float(r.q),J,20,LONG,1.,14400) for r in t.itertuples()]


def time_run(k,nproc):
    TD(k).mkdir(exist_ok=True);todo=[j for j in jobs(k) if not (TD(k)/f'prof_{j[0]}.npz').exists()];V.OUT=TD(k)   # список до смены папки: zones читает карты из data
    try:V.run(V.timeprof,todo,nproc)
    finally:V.OUT=D


def long_run(k,nproc):
    todo=[j for j in long_jobs(k) if not (TD(k)/f'prof_{j[0]}.npz').exists()];V.OUT=TD(k);V.BUDGET=2400.
    try:V.run(V.timeprof,todo,nproc)
    finally:V.OUT=D


def load(k,key):
    z=np.load(TD(k)/f'prof_{key}.npz');return pd.DataFrame(z['values'],columns=z['columns']),json.loads(str(z['meta'])),z['hours'],z['pressure'],z['liquid']


def cycles(d):
    """Последние 20 полных циклов между максимумами Рзаб: период, размах и среднее каждого цикла и их разброс."""
    from scipy.signal import find_peaks
    y=d.pwf.to_numpy();t=d.hour.to_numpy();pk=find_peaks(y,prominence=1e-4)[0];pk=pk[(pk>0)&(pk<len(y)-1)]
    if len(pk)<21:return None
    pk=pk[-21:];den=y[pk-1]-2*y[pk]+y[pk+1];off=np.where(abs(den)>1e-14,.5*(y[pk-1]-y[pk+1])/np.where(abs(den)>1e-14,den,1.),0.)
    tp=t[pk]+off*(t[1]-t[0]);per=np.diff(tp)*60;amp=np.array([np.ptp(y[a:b+1]) for a,b in zip(pk[:-1],pk[1:])]);mean=np.array([y[a:b].mean() for a,b in zip(pk[:-1],pk[1:])])
    return dict(i0=int(pk[0]),i1=int(pk[-1]),period=float(per.mean()),period_spread=float(np.ptp(per)/per.mean()),amp=float(amp.mean()),amp_spread=float(np.ptp(amp)/amp.mean()),mean_spread=float(np.ptp(mean)/amp.mean()))


def sumjob(a):
    k,key=a;d,m,hh,P,Lq=load(k,key);r=dict(key=key,case=m['case'],law=m['law'],k=k,N=m['N'],q=m['q'],J=m['J'],pres=m['pres'],pwf0=m['pwf0'],dt=m['dt'],tol=m['tol'],hours=m['hours'],reason=m['reason'],end=m['end'])
    try:nu,sg,om=S.Point(k,m['N'],m['q'],m['case']).spectrum(1/m['J'],True);r.update(nunst=nu,sigma_lin=sg,period_lin=120*np.pi/om if om>1e-9 else np.nan)
    except (ArithmeticError,ValueError,RuntimeError):r.update(nunst=np.nan,sigma_lin=np.nan,period_lin=np.nan)
    c=None;w=d
    if m['reason']!='horizon':kind='stop'
    else:
        tail=d[d.hour>=d.hour.iat[-1]-24];w=tail
        if np.ptp(tail.pwf)<1e-3:kind='same' if abs(tail.pwf.iat[-1]-m['pwf0'])<1e-2 else 'shift'
        else:
            c=cycles(d);kind='cycle' if c and max(c['period_spread'],c['amp_spread'],c['mean_spread'])<.01 else 'unsettled'
            if c:w=d.iloc[c['i0']:c['i1']+1]
    y=w.pwf.to_numpy();p5,p50,p95=np.percentile(y,[5,50,95])
    r.update(kind=kind,p5=p5,p50=p50,p95=p95,pmin=float(d.pwf.min()),pmax=float(d.pwf.max()),q_at_p95=m['J']*(m['pres']-p95),q_at_p5=m['J']*(m['pres']-p5),
        pwf_end=d.pwf.iat[-1],qin_end=d.qin.iat[-1],qout_end=d.qout.iat[-1],qout_p5=float(np.percentile(w.qout,5)),qout_p95=float(np.percentile(w.qout,95)),
        pwh_p5=float(np.percentile(w.pwh,5)),pwh_p95=float(np.percentile(w.pwh,95)),liq_top_0=Lq[0,-1],liq_top_end=Lq[-1,-1],liq_min=float(Lq.min()),
        cyc_period=c['period'] if c else np.nan,cyc_amp=c['amp'] if c else np.nan,period_spread=c['period_spread'] if c else np.nan,amp_spread=c['amp_spread'] if c else np.nan,mean_spread=c['mean_spread'] if c else np.nan)
    return r


def time_summary(k,nproc):
    from concurrent.futures import ProcessPoolExecutor
    keys=[(k,j[0]) for j in jobs(k) if (TD(k)/f'prof_{j[0]}.npz').exists()]+[(k,f.stem[5:]) for f in sorted(TD(k).glob(f'prof_*_h{LONG}.npz'))]
    with ProcessPoolExecutor(nproc) as pool:rows=list(pool.map(sumjob,keys))
    t=pd.DataFrame(rows);t.to_csv(D/f'single_{k}_time.csv',index=False);return t


# ---------- Рисунки ----------

def color(fam,t):return '#111111' if t=='base' else R.PAL[[x for x in A.GROUP[fam] if x!='base'].index(t)]


def nofv_job(a):
    k,t=a;out=[]
    for q in V.qgrid(t) if t not in V.OLD else S.QGRID:
        if q<40 or q>200.5:continue
        try:out.append((float(q),float(C.steady(NOFV[k],NF,float(q),t)[2][0])))
        except (ArithmeticError,ValueError,RuntimeError):pass
    return t,out


def nofv(k,nproc):
    """VLP того же замыкания без скоростного перехода (только для Shi), узлы от 40 до 200 м3/сут. Кэш в data/single_<код>_nofv.json."""
    if k not in NOFV:return {}
    cf=D/f'single_{k}_nofv.json'
    if cf.exists():return json.loads(cf.read_text())
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(nproc) as pool:out=dict(pool.map(nofv_job,[(k,t) for t in V.TAGS]))
    cf.write_text(json.dumps(out));return out


def minima(k,nproc):
    cf=D/f'single_{k}_min.json'
    if cf.exists():return {t:tuple(v) if v else None for t,v in json.loads(cf.read_text()).items()}
    import spread as P
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(nproc) as pool:out={j[0]:m for j,m in pool.map(P.minjob,[(t,k,NF) for t in V.TAGS])}
    cf.write_text(json.dumps(out));return out


def head(k):
    return f'{R.base_text()}; в каждом семействе меняется один параметр.\nЗамыкание {name(k)}, линейная IPR, сетка {NF} ячеек, линейный анализ устойчивости стационара, шаг по дебиту 1 м³/сут до 40 и 4 м³/сут до 100'


def wintext(lo,hi):
    """Окно устойчивости по PI в узле: нижняя граница 0,01 значит, что снизу окно не ограничено в проверенном диапазоне."""
    return f'PI < {num(hi,2)}' if lo<=.0101 else f'PI {num(lo,2)} … {num(hi,2)}'


def fig_window(k,Z,mins):
    """Окно устойчивости по PI вдоль каждой кривой: нижняя граница колебательная, верхняя статическая (PI < 1/|наклон VLP|)."""
    f,axs=plt.subplots(2,2,figsize=(13.5,9.2))
    for ax,(fam,ttl) in zip(axs.ravel(),V.FAMILY.items()):
        xmax=0.
        for t in A.GROUP[fam]:
            z=Z[t];col=color(fam,t);w=z[z.zone!='none'];w=w[w.q<=min(100.,(mins[t][0] if mins.get(t) else 100.)+8)]
            if not len(w):continue
            hi=np.minimum(w.J_hi.to_numpy(),100.);lo=np.maximum(w.J_lo.to_numpy(),.01);xmax=max(xmax,w.q.iat[-1])
            ax.fill_between(w.q,lo,hi,color=col,alpha=.10,lw=0);ax.plot(w.q,hi,color=col,lw=1.6,ls=(0,(4,2.2)));ax.plot(w.q,lo,color=col,lw=1.9)
            ax.annotate(f'{R.level(fam,t):g}',(w.q.iat[0],hi[0]),xytext=(-3,5),textcoords='offset points',fontsize=8.5,color=col,ha='right',fontweight='bold')
            nn=z[z.zone=='none']
            if len(nn):ax.axvspan(0,w.q.iat[0]-.5,ymin=0,ymax=.018,color=col,alpha=.9,lw=0)
        ax.axhline(1.,color='#777',lw=.8,ls=':');ax.set_yscale('log');ax.set_ylim(.01,100);ax.set_xlim(0,xmax*1.03 if xmax else 60)
        ax.set_yticks([.01,.1,1,10,100]);ax.set_yticklabels(['0,01','0,1','1','10','100'])
        ax.set_title(ttl,fontsize=11,loc='left',fontweight='bold');ax.set_xlabel('Дебит жидкости, ст. м³/сут');ax.set_ylabel('PI, ст. м³/(сут·атм)');ax.grid(alpha=.22,which='both')
    h=[Line2D([],[],color='#555',lw=1.9,label='нижняя граница окна: при меньшем PI растут колебания'),Line2D([],[],color='#555',lw=1.6,ls=(0,(4,2.2)),label='верхняя граница окна: при большем PI режим уходит в другую точку (PI = 1/|наклон VLP|)'),
       Line2D([],[],color='#777',lw=.8,ls=':',label='PI = 1')]
    f.legend(handles=h,loc='lower center',ncol=3,fontsize=9,frameon=False)
    f.suptitle(f'Окно устойчивости по PI вдоль кривых VLP, одно замыкание: {name(k)}. Между линиями одного цвета стационар устойчив; число у кривой: значение параметра семейства\n{head(k)}\n'
               'Кривые показаны до минимума VLP (правее устойчиво при любом PI). Нижняя граница на отметке 0,01 значит, что снизу окно не ограничено в проверенном диапазоне',fontsize=9.3)
    f.tight_layout(rect=(0,.035,1,.91));f.savefig(FIG/f'single_{k}_window.png',dpi=140);plt.close(f)


def labels(ax,ends,dark=False):
    lo,hi=ax.get_ylim();ys=R.spread([e[1] for e in ends],.035*(hi-lo));xmax=max(e[0] for e in ends)
    for (x,y,s,c),yy in zip(ends,ys):ax.annotate(s,(x,y),xytext=(xmax*1.035,yy),fontsize=9.5,color='k' if dark else c,va='center',fontweight='bold',arrowprops=dict(arrowstyle='-',color='#999',lw=.6,shrinkA=0,shrinkB=2))
    ax.set_xlim(0,xmax*1.13)


def fig_family(k,mode,Z,mins,NV):
    f,axs=plt.subplots(2,2,figsize=(13.5,9.6))
    for ax,(fam,ttl) in zip(axs.ravel(),V.FAMILY.items()):
        ends=[];wins=[]
        for t in A.GROUP[fam]:
            z=Z[t];z=z[z.q<=200.5];col=color(fam,t)
            if mode=='zones':
                for v,xs,ys in R.pieces(z,'zone'):
                    if v=='none':ax.plot(xs,ys,color=R.ZC[v],lw=7,alpha=.13,solid_capstyle='butt')
                    ax.plot(xs,ys,color=R.ZC[v],lw=2.3 if v!='none' else 1.7,ls='-' if v!='none' else (0,(4,2.2)),solid_capstyle='butt')
            else:
                for v,xs,ys in R.pieces(z,'stable_J1'):
                    if not v:ax.plot(xs,ys,color=col,lw=7,alpha=.14,solid_capstyle='butt')
                    ax.plot(xs,ys,color=col,lw=2.3 if v else 1.7,ls='-' if v else (0,(4,2.2)),solid_capstyle='butt')
                for tr in V.transitions(z,'stable_J1'):ax.plot([tr['q']],[np.interp(tr['q'],z.q,z.pwf)],'o',ms=5,mfc='white',mec=col,mew=1.4,zorder=5)
                if NV.get(t):
                    a=np.array(NV[t]);ax.plot(a[:,0],a[:,1],color=col,lw=.9,ls=(0,(1,1.6)),zorder=2)
            if mins.get(t):ax.plot(*mins[t],'^',ms=7,color='k' if mode=='zones' else col,mec='white',mew=.7,zorder=6)
            ends.append((z.q.iat[-1],z.pwf.iat[-1],f'{R.level(fam,t):g}',col))
            w=z[z.zone=='some']
            if mode=='zones' and len(w):wins.append((w.q.iat[0],w.pwf.iat[0],wintext(w.J_lo.iat[0],w.J_hi.iat[0])))
        labels(ax,ends,mode=='zones')
        if mode=='zones' and wins:
            lo,hi=ax.get_ylim();ys=R.spread([e[1] for e in wins],.045*(hi-lo));ys+=max(0.,lo+.02*(hi-lo)-ys.min())-max(0.,ys.max()-hi+.02*(hi-lo))
            for (x,y,txt),yy in zip(wins,ys):
                ax.plot([x],[y],'o',ms=4.2,mfc='white',mec=R.ZC['some'],mew=1.2,zorder=7)
                ax.annotate(txt,(x,y),xytext=(74,yy),fontsize=7.6,color='#8a4b00',va='center',ha='left',zorder=8,bbox=dict(boxstyle='round,pad=.18',fc='white',ec='none',alpha=.8),arrowprops=dict(arrowstyle='-',color='#c98a3a',lw=.6,shrinkA=0,shrinkB=2))
        ax.set_title(ttl,fontsize=11,loc='left',fontweight='bold');ax.set_xlabel('Дебит жидкости, ст. м³/сут');ax.set_ylabel('Забойное давление, атм');ax.grid(alpha=.22)
    if mode=='zones':
        h=[Line2D([],[],color=R.ZC['any'],lw=2.3,label=ZT['any']),Line2D([],[],color=R.ZC['some'],lw=2.3,label=ZT['some']),
           Line2D([],[],color=R.ZC['none'],lw=1.7,ls=(0,(4,2.2)),label=ZT['none']),Line2D([],[],marker='^',color='k',ls='',ms=7,label='минимум VLP')]
        ttl=f'VLP по семействам, одно замыкание: {name(k)}. Цвет: зона устойчивости, число у кривой: значение параметра семейства'
    else:
        h=[Line2D([],[],color='#555',lw=2.3,label='устойчиво при PI = 1'),Line2D([],[],color='#555',lw=1.7,ls=(0,(4,2.2)),label='неустойчиво при PI = 1'),
           Line2D([],[],marker='o',mfc='white',mec='#555',ls='',ms=5,label='смена устойчивости при PI = 1'),Line2D([],[],marker='^',color='#555',ls='',ms=7,label='минимум VLP')]
        if NV:h.append(Line2D([],[],color='#555',lw=.9,ls=(0,(1,1.6)),label=f'то же без скоростного перехода Fv ({name(NOFV[k])}), от 40 м³/сут'))
        ttl=f'VLP по семействам при PI = 1 ст. м³/(сут·атм), одно замыкание: {name(k)}. Цвет и число у кривой: значение параметра семейства'
    f.legend(handles=h,loc='lower center',ncol=len(h),fontsize=9,frameon=False)
    f.suptitle(f'{ttl}\n{head(k)}',fontsize=9.3);f.tight_layout(rect=(0,.035,1,.925))
    f.savefig(FIG/f'single_{k}_{mode}.png',dpi=140);plt.close(f)


S4=HERE.parent/'step4_backflow'/'data'/'stopped.csv'      # исходы шага 4 (схема с обратным током жидкости) для расчётов, остановленных прежней схемой
def backflow(U):
    """Таблица неустойчивых точек, в которой расчёты, остановленные прежней схемой, заменены исходами шага 4 (если его сводка есть).
    Исходный файл single_<k>_unstable.csv не меняется: по нему шаг 4 строит список расчётов."""
    U=U.copy();U['redone']=False;U['old_reason']=U.reason;U['old_end']=U.end
    if not S4.exists():return U
    T4=pd.read_csv(S4)
    for i,r in U.iterrows():
        w=T4[(T4.case==r.case)&(T4.q0==r.q)]
        if r.kind!='stop' or not len(w):continue
        x=w.iloc[0]
        for c in ('kind','p5','p95','pmin','pmax','pwf_end','qin_end','qout_end','period_spread','amp_spread','mean_spread','qout_p5','qout_p95','hours','end','reason'):U.at[i,c]=x[c]
        U.at[i,'cyc_period']=x.period;U.at[i,'cyc_amp']=x.amp;U.at[i,'q_at_p5']=r.J*(r.pres-x.p5);U.at[i,'q_at_p95']=r.J*(r.pres-x.p95);U.at[i,'redone']=True
    return U


def draw_run(ax,r,col,ylo,yhi):
    if r.kind=='dead':
        ax.annotate('',(max(r.qin_end,0),r.pwf_end),(r.q,r.pwf0),arrowprops=dict(arrowstyle='->',color=col,lw=1.,ls=(0,(2,2))),zorder=5)
        ax.plot([max(r.qin_end,0)],[r.pwf_end],'v',ms=7,color=col,zorder=6,clip_on=False);ax.plot([r.q],[r.pwf0],'o',ms=4.5,mfc='white',mec=col,mew=1.2,zorder=6);yhi.append(r.pwf_end);return
    if r.kind in ('cycle','unsettled'):
        ax.plot([r.q_at_p95,r.q_at_p5],[r.p95,r.p5],color=col,lw=4.2,alpha=.95 if r.kind=='cycle' else .45,solid_capstyle='butt',zorder=5)
        ax.plot([r.q],[r.pwf0],'o',ms=4.5,mfc='white',mec=col,mew=1.2,zorder=6);ylo.append(r.p5);yhi.append(r.p95)
    elif r.kind=='shift':
        ax.annotate('',(r.qin_end,r.pwf_end),(r.q,r.pwf0),arrowprops=dict(arrowstyle='->',color=col,lw=1.1),zorder=5);ax.plot([r.qin_end],[r.pwf_end],'s',ms=5,color=col,zorder=6)
        ax.plot([r.q],[r.pwf0],'o',ms=4.5,mfc='white',mec=col,mew=1.2,zorder=6);ylo.append(r.pwf_end);yhi.append(r.pwf_end)
    elif r.kind=='stop':
        ax.plot([r.J*(r.pres-r.pmax),r.J*(r.pres-r.pmin)],[r.pmax,r.pmin],color=col,lw=1.,alpha=.8,zorder=4)
        ax.plot([r.q],[r.pwf0],'x',ms=6.5,color=col,mew=1.6,zorder=6);ylo.append(r.pmin);yhi.append(r.pmax)
    else:ax.plot([r.q],[r.pwf0],'D',ms=5,mfc='white',mec=col,zorder=6)


def fig_range(k,Z,U):
    """Левая часть VLP и исход расчёта во времени из неустойчивых точек. Отрезки идут вдоль IPR: q = J*(Рпл - Рзаб).
    Точки второй неустойчивой зоны (правее главной границы) вынесены на отдельные панели справа."""
    f,axs=plt.subplots(2,3,figsize=(20,10.4),gridspec_kw=dict(width_ratios=[1,1,.9]));U1=U[~U.zone2];U2=U[U.zone2]
    for ax,(fam,ttl) in zip(axs[:,:2].ravel(),V.FAMILY.items()):
        tags=A.GROUP[fam];w=U1[U1.case.isin(tags)];xmax=max(45.,1.3*max(w.q.max(),w.qin_end[w.kind=='shift'].max() if (w.kind=='shift').any() else 0)+4) if len(w) else 45.;ylo,yhi=[],[]
        for t in tags:
            z=Z[t];z=z[z.q<=xmax];col=color(fam,t);ylo.append(z.pwf.min());yhi.append(z.pwf.max())
            for v,xs,ys in R.pieces(z,'stable_J1'):ax.plot(xs,ys,color=col,lw=1.9 if v else 1.2,ls='-' if v else (0,(4,2.2)),alpha=.9)
            ax.annotate(f'{R.level(fam,t):g}',(z.q.iat[-1],z.pwf.iat[-1]),xytext=(4,0),textcoords='offset points',fontsize=9,color=col,va='center',fontweight='bold')
            for r in U1[U1.case==t].itertuples():draw_run(ax,r,col,ylo,yhi)
        ax.set_xlim(0,xmax*1.07);ax.set_ylim(min(ylo)-2,max(yhi)+2);ax.set_title(ttl,fontsize=11,loc='left',fontweight='bold');ax.set_xlabel('Дебит жидкости (приток на забое), ст. м³/сут');ax.set_ylabel('Забойное давление, атм');ax.grid(alpha=.22)
    ax,ax2=axs[0,2],axs[1,2]
    if len(U2):
        ylo,yhi=[],[];pal=['#b5179e','#3b4cc0','#2a9d8f','#e07b39','#7a5c00','#111111']
        for t in U2.case.unique():
            w=U2[U2.case==t];z=Z[t];z=z[(z.q>=w.q.min()-22)&(z.q<=w.q.max()+22)];ylo.append(z.pwf.min());yhi.append(z.pwf.max())
            for v,xs,ys in R.pieces(z,'stable_J1'):ax.plot(xs,ys,color='#444',lw=1.9 if v else 1.2,ls='-' if v else (0,(4,2.2)))
            for i,r in enumerate(w.itertuples()):
                draw_run(ax,r,pal[i%len(pal)],ylo,yhi);d=load(k,r.key)[0];d=d[d.hour>=d.hour.iat[-1]-4]
                ax2.plot(d.hour-d.hour.iat[-1],d.pwf,color=pal[i%len(pal)],lw=1.1,label=f'q₀ = {r.q:g}: P5 … P95 = {num(r.p5,1)} … {num(r.p95,1)} атм, {KIND[r.kind]}')
                if r.kind in ('cycle','unsettled'):
                    for y in (r.p5,r.p95):ax2.axhline(y,color=pal[i%len(pal)],lw=.6,ls=(0,(5,3)))
        ax.set_ylim(min(ylo)-1.5,max(yhi)+1.5);ax.set_title('Вторая неустойчивая зона:\n'+'; '.join(short(t) for t in U2.case.unique()),fontsize=9.5,loc='left',fontweight='bold')
        ax.set_xlabel('Дебит жидкости (приток на забое), ст. м³/сут');ax.set_ylabel('Забойное давление, атм');ax.grid(alpha=.22)
        ax2.set_title('Те же расчёты: Рзаб за последние 4 ч, пунктир P5 и P95',fontsize=9.5,loc='left',fontweight='bold');ax2.set_xlabel('Время до конца расчёта, ч');ax2.set_ylabel('Забойное давление, атм');ax2.grid(alpha=.22)
        lo,hi=ax2.get_ylim();ax2.set_ylim(lo,hi+.42*(hi-lo));ax2.legend(fontsize=7.8,frameon=False,loc='upper left')
    else:
        ax.axis('off');ax2.axis('off')
    nd=int(U.redone.sum()) if 'redone' in U else 0;ns=int((U.kind=='stop').sum())
    h=[Line2D([],[],color='#555',lw=1.9,label='VLP: устойчиво при PI = 1'),Line2D([],[],color='#555',lw=1.2,ls=(0,(4,2.2)),label='VLP: неустойчиво при PI = 1'),
       Line2D([],[],color='#555',lw=4.2,label='Рзаб от P5 до P95, пульсации установились'),Line2D([],[],color='#555',lw=4.2,alpha=.45,label='то же, колебания не установились'),
       Line2D([],[],marker='o',mfc='white',mec='#555',ls='',ms=4.5,label='исходная точка'),
       Line2D([],[],marker='s',color='#555',ls='-',lw=1.1,ms=5,label='ушёл в другую рабочую точку (стрелка: откуда и куда)')]
    if nd:h.append(Line2D([],[],marker='v',color='#555',ls=(0,(2,2)),lw=1.,ms=7,label='фонтан прекратился: Рзаб = Рпл, приток ноль'))
    if ns:h.append(Line2D([],[],marker='x',color='#555',ls='-',lw=1.,ms=6.5,mew=1.6,label='расчёт остановлен; линия: Рзаб от наименьшего до наибольшего до остановки'))
    f.legend(handles=h,loc='lower center',ncol=4,fontsize=9,frameon=False)
    f.suptitle(f'Что происходит на неустойчивом участке VLP: расчёт во времени из неустойчивых точек. Замыкание {name(k)}, PI = 1 ст. м³/(сут·атм), Рпл = Рзаб₀ + q₀/PI и дальше постоянно\n'
               f'{R.base_text()}; в каждом семействе меняется один параметр. Сетка {NF} ячеек, шаг 20 с, возмущение Рпл 0,01 атм на 600 с.\n'
               +(f'{nd} расчётов, которые прежняя схема останавливала, пересчитаны схемой с обратным током жидкости (шаг 4). ' if nd else f'До {HOURS} ч (не установившиеся повторены до {LONG} ч). ')+
               'Отрезки и стрелки идут вдоль IPR (наклон −1/PI). Показана только левая часть кривых; шкалы на панелях разные',fontsize=9.6)
    f.tight_layout(rect=(0,.06,1,.905));f.savefig(FIG/f'single_{k}_range.png',dpi=130);plt.close(f)


def fig_profiles(k,keys,Z,stem):
    rows=len(keys);f,axs=plt.subplots(rows,4,figsize=(17,3.6*rows),squeeze=False,gridspec_kw=dict(width_ratios=[1.05,1.25,1.25,1.15]));cm=plt.get_cmap('Reds')
    for r,key in enumerate(keys):
        d,m,hh,P,Lq=load(k,key);n=m['N'];x=(np.arange(n)+.5)*A.H/n;ax=axs[r,0];z=Z[m['case']]
        for v,xs,ys in R.pieces(z,'stable_J1'):ax.plot(xs,ys,color='#444',lw=2 if v else 1.4,ls='-' if v else (0,(4,2.2)))
        qq=np.array([0,150.]);ax.plot(qq,m['pres']-qq/m['J'],color='#2a6fdb',lw=1,label=f"IPR: Рпл {num(m['pres'],1)} атм, J = {m['J']:g}")
        ax.plot(d.qin,d.pwf,color='#d62728',lw=.8,alpha=.8);ax.plot([m['q']],[m['pwf0']],'o',ms=8,color='#d62728',mec='white',zorder=6)
        xr=max(100.,1.25*m['q']);ax.set_xlim(0,xr);zz=z[z.q<=xr];ax.set_ylim(min(zz.pwf.min(),d.pwf.min())-4,max(zz.pwf.max(),d.pwf.max())+4);ax.set_xlabel('Дебит жидкости, ст. м³/сут');ax.set_ylabel('Забойное давление, атм');ax.grid(alpha=.22);ax.legend(fontsize=7.5,frameon=False,loc='upper right')
        ax.set_title(f"{short(m['case'])}\nq₀ = {num(m['q'],1)} м³/сут, Рзаб₀ = {num(m['pwf0'],1)} атм",fontsize=8.5,loc='left')
        idx=np.unique(np.linspace(0,len(hh)-1,min(len(hh),85)).astype(int));tmax=max(hh[-1],1e-9)
        for ax,Y,lab,lim in ((axs[r,1],Lq,'Доля жидкости, д. ед.',(0,1.02)),(axs[r,2],P,'Давление, атм',None)):
            for j in idx:ax.plot(x,Y[j],color=cm(.18+.82*hh[j]/tmax),lw=.9)
            ax.plot(x,Y[0],color='k',lw=1.1,ls=':',label='начало (стационар)');ax.set_xlabel('Расстояние от забоя, м');ax.set_ylabel(lab);ax.grid(alpha=.22)
            if lim:ax.set_ylim(*lim)
            ax.legend(fontsize=7.5,frameon=False,loc='lower left' if lim else 'upper right')
            sm=plt.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list('r',cm(np.linspace(.18,1,64))),norm=plt.Normalize(0,tmax));cb=f.colorbar(sm,ax=ax,pad=.015,fraction=.045);cb.set_label('Время, ч',fontsize=8)
        axs[r,1].set_title(f"Профили каждые {m['snap']/3600:g} ч, всего {len(hh)}, показано {len(idx)}",fontsize=9,loc='left')
        axs[r,2].set_title(f"Итог: {R.RU.get(m['reason'],m['reason'])}, {num(m['end'],1)} ч",fontsize=9,loc='left')
        ax=axs[r,3];ax.plot(d.hour,d.qin,color='#1f77b4',lw=.9,label='приток на забое');ax.plot(d.hour,d.qout,color='#d62728',lw=.9,label='вынос жидкости на устье')
        ax.set_xlabel('Время, ч');ax.set_ylabel('Дебит жидкости, ст. м³/сут');ax.grid(alpha=.22);ax.legend(fontsize=7.5,frameon=False);ax.ticklabel_format(useOffset=False,style='plain')
        ax.set_title(f"Размах выноса за расчёт: {num(float(d.qout.max()-d.qout.min()),3)} м³/сут",fontsize=9,loc='left')
        tl=d[d.hour>=d.hour.iat[-1]-4]
        if m['reason']=='horizon' and np.ptp(tl.qout)>.5:
            ia=ax.inset_axes([.08,.08,.5,.36]);ia.plot(tl.hour,tl.qin,color='#1f77b4',lw=.8);ia.plot(tl.hour,tl.qout,color='#d62728',lw=.8);ia.tick_params(labelsize=6.5);ia.set_title('последние 4 ч',fontsize=7,pad=2);ia.grid(alpha=.2);ax.legend(fontsize=7.5,frameon=False,loc='upper left')
    m=load(k,keys[0])[1]
    f.suptitle(f"Точка на VLP и что происходит по стволу во времени. Набор подписан в каждой строке, глубина 2500 м, сетка {m['N']} ячеек, {name(k)}, линейная IPR, J = {m['J']:g}, шаг {m['dt']} с, возмущение Рпл 0,01 атм на 600 с.\n"
               'Слева VLP (сплошная: устойчиво при J = 1, пунктир: неустойчиво), рабочая точка и красным путь режима вдоль IPR. Шкалы времени и дебита в строках разные',fontsize=9.5)
    f.tight_layout(rect=(0,0,1,.95 if rows>2 else .9));f.savefig(FIG/f'{stem}.png',dpi=120);plt.close(f)


# ---------- Отчёт ----------

def build(k,nproc=4):
    FIG.mkdir(exist_ok=True);Z={t:V.zones(t,k,NF) for t in V.TAGS};mins=minima(k,nproc);NV=nofv(k,nproc);T=time_summary(k,nproc)
    fig_family(k,'zones',Z,mins,NV);fig_family(k,'J1',Z,mins,NV);fig_window(k,Z,mins)
    p=abc(k);kb=[f'base_q{q:g}_{NF}' for q in p.values() if (TD(k)/f'prof_base_q{q:g}_{NF}.npz').exists()];M=T[(T.N==NF)&(T.dt==20)&(T.tol==1)].sort_values('hours').groupby(['case','q'],as_index=False).last();U=M[M.sigma_lin>0].copy()
    qb={t:next((x['q'] for x in V.transitions(Z[t],'stable_J1') if not x['frm'] and x['to']),np.inf) for t in V.TAGS};U['zone2']=[r.q>qb[r.case] for r in U.itertuples()]
    U.to_csv(D/f'single_{k}_unstable.csv',index=False);U0=U;U=backflow(U0);U.to_csv(D/f'single_{k}_unstable_back.csv',index=False);nd=int(U.redone.sum());fig_range(k,Z,U)
    if kb:fig_profiles(k,kb,Z,f'single_{k}_profiles')
    ko=[]
    for kind in ('cycle','unsettled','shift','stop'):      # профили берутся из расчётов шага 3 (прежняя схема)
        w=U0[(U0.kind==kind)&~U.redone]
        if len(w):ko.append(w.sort_values('end',ascending=False).key.iat[0] if kind=='stop' else w.sort_values('cyc_amp',ascending=False,na_position='last').key.iat[0])
    if ko:fig_profiles(k,ko,Z,f'single_{k}_outcomes')
    import spread as P
    B=pd.DataFrame([P.bounds(t,k,NF) for t in V.TAGS]).set_index('case')
    def brow(fam,t):
        r=B.loc[t];z=Z[t];m=mins.get(t)
        return [V.FAMILY[fam].split(',')[0],f'{R.level(fam,t):g}',f'{num(m[0],1)} / {num(m[1],1)}' if m else 'за сеткой',P.txt(r,'q_none'),P.txt(r,'q_J1'),r.extra_J1.replace('-',' … ') if r.extra_J1 else 'нет']
    cnt=U.groupby('kind').size();tot=len(U)
    def trow(r):
        cyc=r.kind in ('cycle','unsettled');part=r.redone and r.reason!='horizon'
        return [short(r.case),num(r.q,0),num(r.pwf0,1),num(r.pres,1),num(r.sigma_lin,3),num(r.period_lin,0),(f'{R.RU.get(r.old_reason,r.old_reason)}, {num(r.old_end,1)} ч' if r.redone else 'дошёл до конца'),f'{r.hours:g}',KIND[r.kind]+(f" ({R.RU.get(r.reason,r.reason)})" if r.kind=='stop' else ' (расчёт не закончен)' if part else ''),num(r.end,1),
                f'{num(r.p5,1)} … {num(r.p95,1)}' if cyc else (f'{num(r.pmin,1)} … {num(r.pmax,1)}*' if r.kind=='stop' else num(r.pwf_end,1)),num(r.p95-r.p5,2) if cyc else 'нет',
                f'{num(r.qout_p5,1)} … {num(r.qout_p95,1)}' if cyc else f'{num(r.qin_end,1)} / {num(r.qout_end,1)}',num(r.cyc_period,0) if cyc else 'нет',
                f'{num(100*r.period_spread,1)} / {num(100*r.amp_spread,1)} / {num(100*r.mean_spread,1)}' if cyc and np.isfinite(r.period_spread) else 'нет']
    cp=check_points(k);chk=T[[(r.case,r.q) in cp and r.hours==HOURS for r in T.itertuples()]].copy();chk['order']=[cp.index((r.case,r.q)) for r in chk.itertuples()]
    text=f"""# Шаг 3, лист одного замыкания: {name(k)}

Пробный лист: всё построено по одному уравнению дрейфа, {name(k)}{' (Shi и др. 2005, оригинал)' if k==30 else ''}, без сравнения с другими. {R.base_text()}; в каждом из четырёх семейств (ГФ, обводнённость, НКТ, штуцер) меняется один параметр, всего {len(V.TAGS)} наборов. Линейная IPR: q = J·(Рпл − Рзаб). Сетка {NF} ячеек.

На листе три части: семейства VLP с зонами устойчивости (линейный анализ стационара, как в шагах 2 и 3); расчёт во времени из неустойчивых точек с размахом забойного давления P5 … P95; профили по стволу во времени. Это свойства численной модели DynWell: модель не сверена с OLGA и промысловыми данными, на реальную скважину выводы не переносятся.

## Семейства VLP, три зоны устойчивости

J здесь и далее коэффициент продуктивности (PI), ст. м³/(сут·атм): наклон IPR равен −1/J. Через одну точку VLP можно провести IPR с разным PI (меняя пластовое давление), и устойчивость точки от PI зависит. Проверен диапазон PI от 0,01 до 100. Зелёный участок: точка устойчива при любом PI. Оранжевый: только при PI в окне; у начала оранжевого участка подписано окно в этом узле (самое узкое на кривой). Красный пунктир: устойчивого PI нет.

{{{{fig:single_{k}_zones|VLP по семействам, {name(k)}, три зоны устойчивости, сетка {NF} ячеек}}}}

Окно вдоль кривых. Сверху оно ограничено статикой: PI < 1/|наклон VLP|, иначе IPR положе VLP и режим без колебаний уходит в другую рабочую точку. Снизу ограничено колебательной границей: при меньшем PI растут колебания. К минимуму VLP верхняя граница уходит в бесконечность, нижняя исчезает.

{{{{fig:single_{k}_window|Окно устойчивости по PI вдоль кривых VLP, {name(k)}, сетка {NF} ячеек}}}}

## Семейства VLP, устойчивость при J = 1

{'Тонкая точечная линия: то же уравнение без скоростного перехода Fv (' + name(NOFV[k]) + '), посчитано от 40 м³/сут. Где она расходится со сплошной, кривую меняет именно Fv.' if k in NOFV else ''}

{{{{fig:single_{k}_J1|VLP по семействам, {name(k)}, устойчивость при J = 1, сетка {NF} ячеек}}}}

Границы по дебиту, м³/сут (середина интервала между узлами, ± 0,5 до 40 м³/сут и ± 2 от 40 до 100). «< 4»: уже в первом посчитанном узле стационар устойчив (или есть устойчивое окно по J).

{table(['Семейство','Значение','Минимум VLP: q / Рзаб, атм','Левее неустойчиво при любом J','Граница при J = 1','Вторая неустойчивая зона при J = 1, узлы'],[brow(f,t) for f in V.FAMILY for t in A.GROUP[f]])}
## Что происходит на неустойчивом участке: расчёт во времени

Из каждой кривой взяты узлы, где стационар при J = 1 неустойчив по спектру (до четырёх на главном участке, до четырёх во второй зоне). Пластовое давление подобрано так, чтобы IPR проходила через эту точку (Рпл = Рзаб₀ + q₀/J), и дальше постоянно. Возмущение Рпл 0,01 атм на первые 600 с, расчёт до {HOURS} ч, шаг 20 с, поправка Ньютона на каждом шаге. Всего {tot} расчётов.

{f'Прежняя схема (жидкость через грань всегда берётся из нижней ячейки) останавливала {int((U0.kind=="stop").sum())} из них: вынос жидкости на устье падал ниже 1 % или требовался обратный ток. {nd} таких расчётов пересчитаны схемой шага 4 с обратным током жидкости (папка step4_backflow, там же описание схемы и её проверки); в таблице и на рисунке показан их новый исход, а в столбце «Прежняя схема» указано, где останавливался старый расчёт. Длина пересчитанных расчётов: время прежней остановки плюс 240 ч, но не меньше 360 ч.' if nd else ''}

Исходы: {'; '.join(f'{KIND[x]}: {int(cnt.get(x,0))}' for x in KIND if cnt.get(x,0))}. Причины остановки: {'; '.join(f'{R.RU.get(a,a)}: {b}' for a,b in U[U.kind=='stop'].groupby('reason').size().items()) or 'нет'}.

P5 … P95 посчитаны по 20 последним полным циклам. «Пульсации установились» значит, что эти 20 циклов совпадают по периоду, размаху и среднему в пределах 1 %; иначе «колебания не установились», и размах для такого расчёта предварительный. {'«Фонтан прекратился»: расчёт дошёл до конца, Рзаб равно пластовому, приток и вынос жидкости ноль; это покой модели при принятых условиях на устье (жидкость из линии не возвращается), а не остановка счёта. ' if nd else ''}{'Для остановленных расчётов процентили не считаются: в таблице со звёздочкой дан весь диапазон Рзаб до остановки, и это не размах пульсаций.' if (U.kind=='stop').any() else ''}{' Расчёты с пометкой «расчёт не закончен» не доведены до полной длины; исход определён по уже посчитанной части по тому же правилу 20 циклов.' if nd and (U.redone&(U.reason!='horizon')).any() else ''}

{{{{fig:single_{k}_range|Левая часть VLP и исход расчёта во времени из неустойчивых точек, {name(k)}, J = 1}}}}

{table(['Набор','q₀','Рзаб₀, атм','Рпл, атм','σ спектр, 1/ч','Период спектр, мин','Прежняя схема (без обратного тока)','Длина расчёта, ч','Исход','Конец, ч','Рзаб: P5 … P95 (или конечное), атм','P95 − P5, атм','Вынос: P5 … P95 (или приток / вынос в конце), м³/сут','Период, мин','Разброс 20 циклов: период / размах / среднее, %'],[trow(r) for r in U.sort_values(['case','q'],key=lambda c:c.map({t:i for i,t in enumerate(V.TAGS)}) if c.name=='case' else c).itertuples()])}
## Профили по стволу: три точки базы

A далеко справа от границы (q = {p.get('A',0):g}), B правее границы устойчивости при J = 1 (q = {p.get('B',0):g}), C левее (q = {p.get('C',0):g}). В модели нефть и вода идут без взаимного проскальзывания, поэтому доля воды в жидкости по стволу постоянна и отдельным профилем не показана.

{{{{fig:single_{k}_profiles|Точки A, B, C на VLP базы и профили по стволу во времени, {name(k)}}}}}

## Проверка по сетке, шагу и допуску Ньютона

Точки B и C базы и одна точка второй неустойчивой зоны повторены на 800 ячейках, с шагом 10 с и с допуском Ньютона ×0,01 (все на {HOURS} ч). Таблица относится к прежней схеме без обратного тока: в точке C она останавливается. Продолжение точки C схемой с обратным током и её проверки по сетке, шагу и допуску даны в отчёте шага 4.

{table(['Набор','q₀','Сетка','Шаг, с','Допуск','σ спектр, 1/ч','Исход','Конец, ч','Рзаб: P5 … P95, атм','P95 − P5, атм','Период, мин','Наим. … наиб. Рзаб за расчёт, атм','Приток / вынос в конце, м³/сут'],[[short(r.case),num(r.q,0),r.N,r.dt,'×0,01' if r.tol<1 else 'база',num(r.sigma_lin,4),KIND[r.kind]+(f" ({R.RU.get(r.reason,r.reason)})" if r.kind=='stop' else ''),num(r.end,1),f'{num(r.p5,2)} … {num(r.p95,2)}' if r.kind in ('cycle','unsettled') else 'нет',num(r.p95-r.p5,2) if r.kind in ('cycle','unsettled') else 'нет',num(r.cyc_period,1) if r.kind in ('cycle','unsettled') else 'нет',f'{num(r.pmin,2)} … {num(r.pmax,2)}',f'{num(r.qin_end,2)} / {num(r.qout_end,2)}'] for r in chk.sort_values(['order','N','dt','tol'],ascending=[True,True,False,False]).itertuples()])}
## Профили по стволу: характерные исходы

По одному расчёту прежней схемы на каждый вид исхода (для пульсаций взят расчёт с наибольшим размахом{', для остановленных самый длинный' if (U.kind=='stop').any() else ''}).{' Профили для исходов с обратным током жидкости (пульсации левее границы, прекращение фонтана) показаны в отчёте шага 4.' if nd else ''}

{{{{fig:single_{k}_outcomes|Характерные исходы на неустойчивом участке и профили по стволу, {name(k)}}}}}

"""
    text=text.replace('|–|','|нет|').replace('|–|','|нет|')
    (HERE/f'single_{k}_body.md').write_text(text,encoding='utf8')
    cf=HERE/f'single_{k}_conclusions.md';text+=cf.read_text(encoding='utf8') if cf.exists() else ''
    rep=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'![{m[2]}](figures/{m[1]}.png)\n\n*{m[2]}*',text)
    git=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'*Рисунок «{m[2]}»: `figures/{m[1]}.png` в архиве и в PDF.*',text)
    (HERE/f'single_{k}_report.md').write_text(rep,encoding='utf8');(HERE/f'SINGLE_{k}.md').write_text(git,encoding='utf8')
    subprocess.run(['pandoc',f'single_{k}_report.md','-f','gfm','-t','html','-s','--metadata',f'title=DynWell. Шаг 3. Лист одного замыкания: {name(k)}','-c','style.css','-o',f'single_{k}_report.html'],cwd=HERE,check=True)
    from weasyprint import HTML
    HTML(str(HERE/f'single_{k}_report.html')).write_pdf(str(HERE/f'DynWell_Step3_Single_{name(k)}.pdf'))
    print('single ok');return T


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--law',type=int,default=30);ap.add_argument('--jobs',type=int,default=4);args=ap.parse_args()
    if args.stage in ('time','all'):time_run(args.law,args.jobs)
    if args.stage in ('long','all'):
        time_summary(args.law,args.jobs);long_run(args.law,args.jobs)
    if args.stage=='tsum':print(time_summary(args.law,args.jobs).to_string())
    if args.stage in ('report','all'):build(args.law,args.jobs)
