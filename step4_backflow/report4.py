"""Шаг 4. Отчёт: сводка по расчётам с обратным током, рисунки, README.md и PDF.

    python step4_backflow/report4.py          # из корня репозитория, после стадий check, pointc, pointc_checks, redo, fine
Все числа берутся из data/prof_*.npz и data/check.csv, руками ничего не вписывается.
"""
import json,subprocess,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(HERE)]
import back as B
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from report import table,cond
import pi as S,compare as C,atlas as A
D=B.OUT;FIG=HERE/'figures';H=A.H
MAIN='base_q18_400'
VAR=[(MAIN,'основной: 400 ячеек, шаг 20 с'),('base_q18_400_dt10','шаг 10 с'),('base_q18_400_tol','допуск Ньютона ×0,01'),
     ('base_q18_400_e0.01','остаточная плёнка 1e-2'),('base_q18_400_e0.0001','остаточная плёнка 1e-4'),('base_q18_800','800 ячеек'),('base_q18_200','200 ячеек')]
KIND={'dead':'фонтан прекратился','cycle':'установившиеся пульсации','unsettled':'колебания не установились','shift':'ушёл в другую рабочую точку','same':'остался в исходной точке (устойчив)','stop':'расчёт остановлен'}
COLOR=['#111111','#1f77b4','#d62728','#2ca02c','#9467bd','#ff7f0e','#7f7f7f']


def num(x,nd=2):
    return 'нет' if x is None or (isinstance(x,float) and not np.isfinite(x)) else f'{x:.{nd}f}'.replace('.',',')
def have(key):return (D/f'prof_{key}.npz').exists() or (key in PART and (D/f'ck_{key}.npz').exists())
PART={'base_q18_800':('base',18.,800,720.)}      # расчёты, которые можно показать по сохранённому состоянию, пока они не закончены: ключ -> скважина, q0, сетка, полная длина в часах
PART.update({j[0]:(j[3],j[4],j[2],j[7]) for j in B.stopped_jobs() if j[3] in ('choke14','choke20')})     # штуцеры 14 и 20 мм: расчёты идут медленно (частое дробление шага)
def get(key):
    """Готовый расчёт или, для ключей из PART, его сохранённое состояние (reason = 'считается')."""
    if (D/f'prof_{key}.npz').exists():return B.load(key)
    import shutil,tempfile
    tag,q,n,hrs=PART[key];tmp=Path(tempfile.gettempdir())/f'ck_{key}.npz';shutil.copy(D/f'ck_{key}.npz',tmp);c=np.load(tmp,allow_pickle=True)
    d=pd.DataFrame(c['data'],columns=B.COLS);x,a,o,e=C.steady(30,n,q,tag);a=S.with_pi(a,o,q,1.)
    return d,dict(key=key,k=30,N=n,case=tag,q=q,J=1.,pres=float(a[-1]),pwf0=float(o[0]),dt=10 if key.endswith('_dt10') else 20,hours=hrs,tol=.01 if key.endswith('_tol') else .1 if key.endswith('_tol0.1') else 1.,snap=3600,eres=-B.ERES if key.endswith('_rat') else B.ERES,reason='считается',end=float(d.hour.iat[-1])),c['sh'],c['sx']
def head(n=400,dt=20,hours=720):return f'S-ref (Shi и др., 2005), {cond("base")}, PI = 1 м³/(сут·атм), сетка {n} ячеек, шаг {dt} с, {hours:g} ч'


def cycles(d,ncyc=20,skip=0):
    """ncyc полных циклов между главными максимумами Рзаб (skip последних циклов пропустить): период, размах, среднее и их разброс."""
    y=d.pwf.to_numpy();t=d.hour.to_numpy();span=np.ptp(y[t>=t[-1]-24])
    if span<1e-3:return None
    pk=find_peaks(y,prominence=.3*span)[0];pk=pk[(pk>0)&(pk<len(y)-1)]
    if skip:pk=pk[:-skip]
    if len(pk)<ncyc+1:return None
    pk=pk[-(ncyc+1):];den=y[pk-1]-2*y[pk]+y[pk+1];off=np.where(abs(den)>1e-14,.5*(y[pk-1]-y[pk+1])/np.where(abs(den)>1e-14,den,1.),0.)
    tp=t[pk]+off*(t[1]-t[0]);per=np.diff(tp)*60;amp=np.array([np.ptp(y[a:b+1]) for a,b in zip(pk[:-1],pk[1:])]);mean=np.array([y[a:b].mean() for a,b in zip(pk[:-1],pk[1:])])
    return dict(i0=int(pk[0]),i1=int(pk[-1]),period=float(per.mean()),period_spread=float(np.ptp(per)/per.mean()),amp=float(amp.mean()),amp_spread=float(np.ptp(amp)/amp.mean()),
                mean=float(mean.mean()),mean_spread=float(np.ptp(mean)/amp.mean()))


def summ(key,label):
    d,m,hh,X=get(key);q0=m['q'];nan=float('nan')
    r=dict(key=key,label=label,case=m['case'],N=m['N'],dt=m['dt'],tol=m['tol'],eres=m['eres'],reason=m['reason'],end=m['end'],pres=m['pres'],pwf0=m['pwf0'],q0=q0)
    bk=d[d.nback>0];r['first_back']=float(bk.hour.iat[0]) if len(bk) else nan
    tail=d[d.hour>=d.hour.iat[-1]-24];c=cycles(d);c2=cycles(d,20,20)
    if m['reason'] not in ('horizon','считается'):kind='stop'
    elif np.ptp(tail.pwf)<1e-3:kind='same' if abs(tail.pwf.iat[-1]-m['pwf0'])<1e-2 else 'dead' if abs(tail.qin.iat[-1])<.01*q0 and tail.qout.max()<.01*q0 else 'shift'
    else:kind='cycle' if c and max(c['period_spread'],c['amp_spread'],c['mean_spread'])<.01 else 'unsettled'
    w=d.iloc[c['i0']:c['i1']+1] if c else tail;p5,p50,p95=np.percentile(w.pwf,[5,50,95]);zb=w.zback[w.zback>0]
    r.update(kind=kind,p5=p5,p50=p50,p95=p95,pmin=float(w.pwf.min()),pmax=float(w.pwf.max()),
        period=c['period'] if c else nan,amp=c['amp'] if c else nan,period_spread=c['period_spread'] if c else nan,amp_spread=c['amp_spread'] if c else nan,mean_spread=c['mean_spread'] if c else nan,
        d_period=(c['period']-c2['period'])/c['period'] if c and c2 else nan,d_amp=(c['amp']-c2['amp'])/c['amp'] if c and c2 else nan,d_mean=(c['mean']-c2['mean'])/c['amp'] if c and c2 else nan,
        cyc_from=float(w.hour.iat[0]),cyc_to=float(w.hour.iat[-1]),qout_p5=float(np.percentile(w.qout,5)),qout_p95=float(np.percentile(w.qout,95)),
        qin_mean=float(w.qin.iloc[:-1].mean()),qout_mean=float(w.qout.iloc[:-1].mean()),qin_min=float(w.qin.min()),qin_max=float(w.qin.max()),qout_max=float(w.qout.max()),qout_min=float(w.qout.min()),
        noflow=float((w.qout<.01*q0).mean()),back_share=float((w.nback>0).mean()),back_depth=float(H-zb.min()) if len(zb) else nan,nback_max=int(w.nback.max()),
        pwh_p5=float(np.percentile(w.pwh,5)),pwh_p95=float(np.percentile(w.pwh,95)),amax=float(d.amax.max()),jgmin=float(d.jgmin.min()),
        pwf_end=float(d.pwf.iat[-1]),qin_end=float(d.qin.iat[-1]),qout_end=float(d.qout.iat[-1]),gas_end=float(d.gasout.iat[-1]),hours=m['hours'],
        gas_mean=float(w.gasout.iloc[:-1].mean()),liq_min=float(w.liquid.min()),liq_max=float(w.liquid.max()),sub=int(d['sub'].sum()),iters=float(d.iters.iloc[1:].mean()),steps=len(d)-1)
    return r


def summary():
    T=pd.DataFrame([summ(k,l) for k,l in VAR if have(k)]);T.to_csv(D/'summary.csv',index=False);return T


def stopped_summary():
    """4.4: исходы новой схемы для расчётов листа S-ref, остановленных прежней схемой (плюс точка C)."""
    U=pd.read_csv(ROOT/'step3_vlp_families'/'data'/'single_30_unstable.csv');U=U[(U.kind=='stop')&(U.N==400)];rows=[]
    for j in B.stopped_jobs()+[B.job('base',18)]:
        if not have(j[0]):continue
        r=summ(j[0],j[0]);o=U[(U.case==r['case'])&(U.q==r['q0'])].iloc[0];r.update(old_reason=o.reason,old_end=o.end,sigma_lin=o.sigma_lin);rows.append(r)
    T=pd.DataFrame(rows)
    if len(T):T.to_csv(D/'stopped.csv',index=False)
    return T


def merged(T4):
    """Таблица неустойчивых точек листа S-ref, в которой остановленные расчёты заменены исходами новой схемы."""
    U=pd.read_csv(ROOT/'step3_vlp_families'/'data'/'single_30_unstable.csv');U['redone']=False
    for i,r in U.iterrows():
        if r.kind!='stop':continue
        w=T4[(T4.case==r.case)&(T4.q0==r.q)] if len(T4) else []
        if not len(w):continue
        x=w.iloc[0];kind=x.kind
        for c in ('p5','p95','pmin','pmax','pwf_end','qin_end'):U.at[i,c]=x[c]
        U.at[i,'kind']=kind;U.at[i,'q_at_p5']=r.J*(r.pres-x.p5);U.at[i,'q_at_p95']=r.J*(r.pres-x.p95);U.at[i,'redone']=True
    return U


def fig_range(T4):
    """Тот же рисунок, что single_30_range шага 3, но остановленные расчёты заменены исходами новой схемы."""
    import single as SG
    from matplotlib.lines import Line2D
    V,R3,AA=SG.V,SG.R,SG.A;k=30;Z={t:V.zones(t,k,SG.NF) for t in V.TAGS};U=merged(T4);U=U[~U.zone2]
    def draw(ax,r,col,ylo,yhi):
        if r.kind=='dead':
            ax.annotate('',(max(r.qin_end,0),r.pwf_end),(r.q,r.pwf0),arrowprops=dict(arrowstyle='->',color=col,lw=1.,ls=(0,(2,2))),zorder=5)
            ax.plot([max(r.qin_end,0)],[r.pwf_end],'v',ms=7,color=col,zorder=6,clip_on=False);ax.plot([r.q],[r.pwf0],'o',ms=4.5,mfc='white',mec=col,mew=1.2,zorder=6);yhi.append(r.pwf_end)
        else:SG.draw_run(ax,r,col,ylo,yhi)
    f,axs=plt.subplots(2,2,figsize=(15,10.6))
    for ax,(fam,ttl) in zip(axs.ravel(),V.FAMILY.items()):
        tags=AA.GROUP[fam];w=U[U.case.isin(tags)];xmax=max(45.,1.3*max(w.q.max(),w.qin_end[w.kind=='shift'].max() if (w.kind=='shift').any() else 0)+4) if len(w) else 45.;ylo,yhi=[],[]
        for t in tags:
            z=Z[t];z=z[z.q<=xmax];col=SG.color(fam,t);ylo.append(z.pwf.min());yhi.append(z.pwf.max())
            for v,xs,ys in R3.pieces(z,'stable_J1'):ax.plot(xs,ys,color=col,lw=1.9 if v else 1.2,ls='-' if v else (0,(4,2.2)),alpha=.9)
            ax.annotate(f'{R3.level(fam,t):g}',(z.q.iat[-1],z.pwf.iat[-1]),xytext=(4,0),textcoords='offset points',fontsize=9,color=col,va='center',fontweight='bold')
            for r in U[U.case==t].itertuples():draw(ax,r,col,ylo,yhi)
        ax.set_xlim(0,xmax*1.07);ax.set_ylim(min(ylo)-2,max(yhi)+2);ax.set_title(ttl,fontsize=11,loc='left',fontweight='bold');ax.set_xlabel('Дебит жидкости (приток на забое), ст. м³/сут');ax.set_ylabel('Забойное давление, атм');ax.grid(alpha=.22)
    h=[Line2D([],[],color='#555',lw=1.9,label='VLP: устойчиво при PI = 1'),Line2D([],[],color='#555',lw=1.2,ls=(0,(4,2.2)),label='VLP: неустойчиво при PI = 1'),
       Line2D([],[],color='#555',lw=4.2,label='Рзаб от P5 до P95, пульсации установились'),Line2D([],[],color='#555',lw=4.2,alpha=.45,label='то же, колебания не установились'),
       Line2D([],[],marker='o',mfc='white',mec='#555',ls='',ms=4.5,label='исходная точка'),
       Line2D([],[],marker='s',color='#555',ls='-',lw=1.1,ms=5,label='ушёл в другую рабочую точку'),
       Line2D([],[],marker='v',color='#555',ls=(0,(2,2)),lw=1.,ms=7,label='фонтан прекратился: Рзаб = Рпл, приток ноль'),
       Line2D([],[],marker='x',color='#555',ls='-',lw=1.,ms=6.5,mew=1.6,label='расчёт остановлен; линия: Рзаб от наименьшего до наибольшего')]
    f.legend(handles=h,loc='lower center',ncol=4,fontsize=9,frameon=False)
    n=int(U.redone.sum());left=int(((U.kind=='stop')&~U.redone).sum())
    f.suptitle('Неустойчивый участок VLP с учётом обратного тока жидкости: исход расчёта во времени из неустойчивых точек\n'
               f'S-ref (Shi и др., 2005), PI = 1 ст. м³/(сут·атм), Рпл = Рзаб₀ + q₀/PI. {R3.base_text()}; в каждом семействе меняется один параметр\n'
               f'Сетка {SG.NF} ячеек, шаг 20 с. Новой схемой пересчитано {n} расчётов, остановленных прежней'+(f'; ещё не пересчитано {left} (крестики прежней схемы)' if left else '')+'. Отрезки и стрелки идут вдоль IPR',fontsize=9.6)
    f.tight_layout(rect=(0,.06,1,.955));f.savefig(FIG/'back_range.png',dpi=130);plt.close(f);return U


def envelope(d,step=2.):
    b=(d.hour//step).astype(int);g=d.groupby(b).pwf;return (g.min().index+.5)*step,g.min().to_numpy(),g.max().to_numpy()


def fig_series(T):
    r=T[T.key==MAIN].iloc[0];d,m,_,_=B.load(MAIN);o=np.load(ROOT/'step3_vlp_families'/'data'/'single_30'/f'prof_{MAIN}.npz');od=pd.DataFrame(o['values'],columns=o['columns'])
    fig=plt.figure(figsize=(13.5,9.2));gs=fig.add_gridspec(3,3,hspace=.42,wspace=.27,top=.89,bottom=.07,left=.06,right=.985)
    ax=fig.add_subplot(gs[0,:]);x,lo,hi=envelope(d);ax.fill_between(x,lo,hi,color='#1f77b4',alpha=.55,lw=0,label='новая схема: размах Рзаб за каждые 2 ч')
    ax.plot(od.hour,od.pwf,color='k',lw=.9,label=f'прежняя схема (шаг 3): остановка на {od.hour.iat[-1]:.1f} ч'.replace('.',','));ax.plot(od.hour.iat[-1],od.pwf.iat[-1],'x',color='k',ms=9,mew=2)
    ax.axvline(r.first_back,color='#d62728',ls='--',lw=1,label=f'первый обратный ток жидкости: {r.first_back:.1f} ч'.replace('.',','))
    ax.axhline(r.p5,color='#555',ls=':',lw=.9);ax.axhline(r.p95,color='#555',ls=':',lw=.9,label=f'P5…P95 по 20 последним циклам: {num(r.p5,1)}…{num(r.p95,1)} атм')
    ax.axhline(r.pwf0,color='#2ca02c',lw=.9,label=f'стационар (неустойчив): {num(r.pwf0,1)} атм')
    ax.set_xlim(0,d.hour.iat[-1]);ax.set_xlabel('время, ч');ax.set_ylabel('Рзаб, атм');ax.legend(fontsize=7.5,ncol=3,loc='upper center');ax.set_ylim(top=ax.get_ylim()[1]+2.2);ax.grid(alpha=.3);ax.set_title('Забойное давление за весь расчёт',fontsize=10)
    t1=d.hour.iat[-1];w=d[d.hour>=t1-4];xx=w.hour-(t1-4)
    def panel(pos,title,yl):
        a=fig.add_subplot(gs[pos]);a.set_title(title,fontsize=9.5);a.set_xlabel(f'время, ч (последние 4 ч расчёта, от {t1-4:g} ч)');a.set_ylabel(yl);a.grid(alpha=.3);return a
    a=panel((1,0),'Рзаб','атм');a.plot(xx,w.pwf,color='#1f77b4')
    a=panel((1,1),'Приток из пласта и вынос жидкости на устье','м³/сут');a.plot(xx,w.qin,color='#2ca02c',label='приток');a.plot(xx,w.qout,color='#d62728',lw=.9,label='вынос');a.axhline(r.q0,color='#888',ls=':',lw=.8);a.legend(fontsize=8)
    a=panel((1,2),'Зона обратного тока жидкости: нижняя граница','глубина от устья, м');z=np.where(w.zback>0,H-w.zback,np.nan);a.plot(xx,z,color='#9467bd');a.fill_between(xx,0,np.nan_to_num(z),color='#9467bd',alpha=.25,lw=0);a.invert_yaxis()
    a=panel((2,0),'Устьевое давление (перед штуцером)','атм');a.plot(xx,w.pwh,color='#8c564b')
    a=panel((2,1),'Вынос газа на устье (свободный и растворённый)','тыс. м³/сут (ст. усл.)');a.plot(xx,w.gasout/1e3,color='#ff7f0e')
    a=panel((2,2),'Объём жидкости в НКТ','м³ (в поверхностных условиях)');a.plot(xx,w.liquid,color='#17becf')
    fig.suptitle('Точка C базы с обратным током жидкости\n'+head(m['N'],m['dt'],m['hours']),fontsize=10.5)
    fig.savefig(FIG/'back_series.png',dpi=150);plt.close(fig)


def fig_profiles(key=MAIN+'_fine'):
    d,m,hh,X=B.load(key);d=d.iloc[1:].reset_index(drop=True);k,n,q,tag=m['k'],m['N'],m['q'],m['case']
    x0,a,o,e=C.steady(k,n,float(q),tag);a=S.with_pi(a,o,q,m['J']);args=(*a[:7],a[8],a[9],a[-1],m['eres'])
    y=d.pwf.to_numpy();pk=find_peaks(y,prominence=.3*np.ptp(y))[0];ia,ib=pk[-2],pk[-1];ta,tb=d.hour[ia],d.hour[ib];T=(tb-ta)*60
    sel=[i for i,h in enumerate(hh) if ta-1e-9<=h<=tb+1e-9];F=[B.fields(np.ascontiguousarray(X[i]),*args) for i in sel];ph=[(hh[i]-ta)*60 for i in sel]
    dep=H-(np.arange(n)+.5)*H/n;depf=H-(np.arange(n)+1)*H/n;cm=plt.get_cmap('turbo');top=200
    fig,ax=plt.subplots(2,3,figsize=(13.5,9));fig.subplots_adjust(top=.88,bottom=.06,left=.06,right=.93,hspace=.3,wspace=.38)
    a0=ax[0,0];xx=(d.hour-ta)*60;a0.plot(xx,d.pwf,color='#1f77b4',label='Рзаб, атм');a0.set_xlabel('время от начала цикла, мин');a0.set_ylabel('Рзаб, атм');a0.grid(alpha=.3)
    a0.axvspan(0,T,color='#ffe9a8',alpha=.5,lw=0);b0=a0.twinx();b0.plot(xx,d.qout,color='#d62728',lw=.8);b0.set_ylabel('вынос жидкости, м³/сут',color='#d62728')
    for p in ph:a0.plot(p,np.interp(p,xx,d.pwf),'o',ms=3.2,color=cm(p/T))
    a0.set_xlim(-T*.6,T*1.15);a0.set_title(f'Один цикл ({num(T,1)} мин) и моменты снимков',fontsize=9.5)
    def draw(a,j,title,xl,lim=None,scale=1.,dd=dep):
        for f,p in zip(F,ph):
            s=slice(None) if lim is None else dd<=lim;a.plot(f[j][s]*scale,dd[s],color=cm(p/T),lw=.9)
        a.invert_yaxis();a.set_title(title,fontsize=9.5);a.set_xlabel(xl);a.set_ylabel('глубина от устья, м');a.grid(alpha=.3)
    draw(ax[0,1],1,'Доля жидкости, весь ствол','доля жидкости в сечении')
    draw(ax[0,2],1,f'Доля жидкости, верхние {top} м','доля жидкости в сечении',top)
    draw(ax[1,0],2,f'Приведённая скорость жидкости, верхние {top} м','см/с (меньше нуля: вниз)',top,100.,depf);ax[1,0].axvline(0,color='k',lw=.8);xl=ax[1,0].get_xlim();ax[1,0].axvspan(xl[0],0,color='#d62728',alpha=.08,lw=0);ax[1,0].set_xlim(xl)
    draw(ax[1,1],3,f'Приведённая скорость газа, верхние {top} м','м/с',top,1.,depf)
    pm=np.mean([f[0] for f in F],axis=0)
    for f,p in zip(F,ph):ax[1,2].plot(f[0]-pm,dep,color=cm(p/T),lw=.9)
    ax[1,2].invert_yaxis();ax[1,2].set_title('Давление минус среднее за цикл, весь ствол',fontsize=9.5);ax[1,2].set_xlabel('атм');ax[1,2].set_ylabel('глубина от устья, м');ax[1,2].grid(alpha=.3)
    sm=plt.cm.ScalarMappable(cmap=cm,norm=plt.Normalize(0,T));cb=fig.colorbar(sm,cax=fig.add_axes([.945,.1,.012,.75]));cb.set_label('время от начала цикла (максимум Рзаб), мин')
    fig.suptitle(f'Профили по стволу за один цикл, снимки каждые {m["snap"]:g} с, {ta:.2f}…{tb:.2f} ч\n'.replace('.',',')+head(n,m['dt'],m['hours']).rsplit(',',1)[0],fontsize=10)
    fig.savefig(FIG/'back_profiles.png',dpi=150);plt.close(fig)
    lq=np.array([f[1] for f in F]);jl=np.array([f[2] for f in F])
    return dict(period=T,snaps=len(sel),liq_top_min=float(lq[:,-1].min()),liq_top_max=float(lq[:,-1].max()),jl_min=float(jl.min()),jl_min_depth=float(depf[np.unravel_index(jl.argmin(),jl.shape)[1]]),
                back_depth=float(depf[np.where((jl<0).any(0))[0].min()]) if (jl<0).any() else float('nan'),hour_from=float(ta),hour_to=float(tb))


def fig_checks(T):
    fig,ax=plt.subplots(1,3,figsize=(13.5,4.6));fig.subplots_adjust(top=.8,bottom=.13,left=.06,right=.985,wspace=.25)
    for (key,label),col in zip(VAR,COLOR):
        if not have(key):continue
        r=T[T.key==key].iloc[0]
        if r.kind not in ('cycle','unsettled'):continue
        d,m,_,_=get(key);i1=cycles(d)['i1'];t1=d.hour[i1];w=d[(d.hour>=t1-2.6*r.period/60)&(d.hour<=t1+.1*r.period/60)];xx=(w.hour-t1)*60
        lw=2.2 if key==MAIN else 1.;ax[0].plot(xx,w.pwf,color=col,lw=lw,label=label+('' if m['reason']=='horizon' else f' (не закончен, {m["end"]:.0f} ч)'));ax[1].plot(xx,w.qout,color=col,lw=lw);ax[2].plot(xx,np.where(w.zback>0,H-w.zback,np.nan),color=col,lw=lw)
    for a,t,yl in zip(ax,('Рзаб','Вынос жидкости на устье','Нижняя граница зоны обратного тока'),('атм','м³/сут','глубина от устья, м')):
        a.set_title(t,fontsize=9.5);a.set_xlabel('время до последнего максимума Рзаб, мин');a.set_ylabel(yl);a.grid(alpha=.3)
    ax[2].invert_yaxis();ax[0].legend(fontsize=7.5,loc='lower left')
    fig.suptitle('Проверки точки C: последние циклы, совмещённые по максимуму Рзаб\nS-ref, '+cond('base')+', PI = 1, 720 ч',fontsize=10)
    fig.savefig(FIG/'back_checks.png',dpi=150);plt.close(fig)


def variants44():
    """Проверки точек 4.4: те же расчёты на 800 ячейках, с шагом 10 с, с допуском Ньютона x0,01 и с другим вариантом плёнки (rat).
    Незаконченный расчёт показывается по сохранённому состоянию (ck) с пометкой."""
    import re as _re,shutil,tempfile
    rows=[];base={(j[3],j[4]):j for j in B.stopped_jobs()+[B.job('base',18)]}
    names=sorted({f.name[5:-4] for f in D.glob('prof_*.npz')}|{f.name[3:-4] for f in D.glob('ck_*.npz')})
    for key in names:
        m=_re.fullmatch(r'([a-z0-9.]+)_q([0-9.]+)_(\d+)((?:_dt10|_tol0\.1|_tol|_rat)?)',key)
        if not m:continue
        tag,q,n,suf=m[1],float(m[2]),int(m[3]),m[4]
        if (tag,q) not in base or (n==400 and not suf) or (tag=='base' and q==18 and suf!='_rat'):continue
        if (D/f'prof_{key}.npz').exists():d,mm,_,_=B.load(key);done=mm['reason'];hrs=mm['hours']
        else:
            tmp=Path(tempfile.gettempdir())/f'v_{key}.npz'
            try:shutil.copy(D/f'ck_{key}.npz',tmp);c=np.load(tmp,allow_pickle=True);d=pd.DataFrame(c['data'],columns=B.COLS)
            except Exception:continue
            done='считается';hrs=base[(tag,q)][7]
        PART[key]=(tag,q,n,hrs);r=summ(key,key);r.update(variant={'':f'{n} ячеек','_dt10':'шаг 10 с','_tol':'допуск Ньютона ×0,01','_tol0.1':'допуск Ньютона ×0,1','_rat':'плёнка rat'}[suf],main=base[(tag,q)][0],reason=done);rows.append(r)
    return pd.DataFrame(rows)


def build():
    FIG.mkdir(exist_ok=True);T=summary();fig_series(T);P=fig_profiles();json.dump(P,open(D/'profiles.json','w'));fig_checks(T);T4=stopped_summary();U4=fig_range(T4)
    ck=pd.read_csv(D/'check.csv');r=T[T.key==MAIN].iloc[0];NM={'chk_base_q21_400':'база, q₀ = 21 (точка B, затухает)','chk_choke20_q120_400':'штуцер 20 мм, q₀ = 120 (пульсации)','chk_base_q18_400_cut':'база, q₀ = 18 (точка C, первые 120 ч)'}
    t1=table(['расчёт','шагов','разница правых частей в стационаре','Рзаб, атм','Руст, атм','приток, м³/сут','вынос, м³/сут','шагов с обратным током','дроблений шага'],
        [[NM[x.key],x.steps,f'{max(x.rhs_M,x.rhs_F):g}',f'{x.d_pwf:g}',f'{x.d_pwh:g}',f'{x.d_qin:g}',f'{x.d_qout:g}',x.nback_max,x['sub']] for _,x in ck.iterrows()])
    t2=table(['величина','значение'],[
        ['исход',KIND[r.kind]],['первый обратный ток жидкости, ч',num(r.first_back,2)],['циклы для оценки, ч',f'{num(r.cyc_from,1)}…{num(r.cyc_to,1)} (20 циклов)'],
        ['период, мин',num(r.period,2)],['Рзаб: P5…P95, атм',f'{num(r.p5,2)}…{num(r.p95,2)}'],['Рзаб: минимум…максимум, атм',f'{num(r.pmin,2)}…{num(r.pmax,2)}'],['Рзаб стационара, атм',num(r.pwf0,2)],
        ['разброс 20 циклов: период, размах, среднее, %',f'{num(100*r.period_spread,2)}; {num(100*r.amp_spread,2)}; {num(100*r.mean_spread,2)}'],
        ['сдвиг против 20 предыдущих циклов: период, размах, среднее, %',f'{num(100*r.d_period,3)}; {num(100*r.d_amp,3)}; {num(100*r.d_mean,3)}'],
        ['приток из пласта: среднее (минимум…максимум), м³/сут',f'{num(r.qin_mean,2)} ({num(r.qin_min,1)}…{num(r.qin_max,1)})'],['вынос жидкости: среднее (минимум…максимум), м³/сут',f'{num(r.qout_mean,2)} ({num(r.qout_min,1)}…{num(r.qout_max,1)})'],
        ['доля времени без выноса жидкости (меньше 1 % от 18 м³/сут)',num(r.noflow,2)],['доля времени с обратным током жидкости',num(r.back_share,2)],
        ['наибольшая глубина зоны обратного тока, м от устья',num(r.back_depth,1)],['наибольшее число ячеек с обратным током',r.nback_max],['Руст: P5…P95, атм',f'{num(r.pwh_p5,2)}…{num(r.pwh_p95,2)}'],
        ['объём жидкости в НКТ: минимум…максимум, м³',f'{num(r.liq_min,2)}…{num(r.liq_max,2)}'],['наибольшее газосодержание в ячейке',num(r.amax,4)],['наименьший поток газа, м/с',f'{r.jgmin:.2g}'.replace('.',',')],
        ['шагов всего, дроблений шага, итераций Ньютона на шаг',f'{r.steps}; {r["sub"]}; {num(r.iters,1)}']])
    def vrow(x):
        cyc=x.kind in ('cycle','unsettled')
        return [x.label,KIND[x.kind]+('' if x.reason=='horizon' else f' (расчёт не закончен: {num(x.end,0)} ч из 720)' if x.reason=='считается' else f' ({x.reason}, {num(x.end,1)} ч)'),num(x.first_back,1),num(x.period,2) if cyc else 'нет',f'{num(x.p5,2)}…{num(x.p95,2)}' if cyc else f'{num(x.p5,3)}…{num(x.p95,3)}',num(x.p95-x.p5,2) if cyc else num(x.p95-x.p5,3),
                num(x.qin_mean,2),num(x.qout_mean,2),num(x.noflow,2) if cyc else 'нет',num(x.back_depth,1),f'{num(100*x.period_spread,2)}; {num(100*x.amp_spread,2)}; {num(100*x.mean_spread,2)}' if cyc else 'нет',x['sub']]
    t3=table(['вариант','исход','первый обратный ток, ч','период, мин','Рзаб P5…P95, атм','P95 − P5, атм','средний приток, м³/сут','средний вынос, м³/сут','доля времени без выноса','глубина зоны обратного тока, м','разброс 20 циклов: период; размах; среднее, %','дроблений шага'],
        [vrow(x) for _,x in T.iterrows()])
    miss=[l for k,l in VAR if not have(k)]
    import single as SG
    ORD=['base','gor50','gor75','water20','water40','tubing50.3','tubing76','tubing100.3','choke8','choke14','choke20'];T4=T4.assign(o=[ORD.index(c) for c in T4.case]).sort_values(['o','q0'])
    OLD={'outside':'обратный ток','вынос < 1 %':'вынос < 1 %','newton':'отказ Ньютона'}
    def srow(x):
        cyc=x.kind in ('cycle','unsettled');why='' if x.reason=='horizon' else ' (расчёт не закончен)' if x.reason=='считается' else f': {x.reason.split(":")[0].replace("newton","отказ Ньютона")} на {num(x.end,1)} ч'
        return [SG.short(x.case),num(x.q0,0),f'{OLD.get(x.old_reason,x.old_reason)}, {num(x.old_end,1)} ч',KIND[x.kind]+why,num(x.hours,0) if x.reason!='считается' else f'{num(x.end,0)} из {num(x.hours,0)}',num(x.period,1) if cyc else 'нет',
                f'{num(x.p5,1)}…{num(x.p95,1)}' if cyc else f'{num(x.pmin,1)}…{num(x.pmax,1)}' if x.kind=='stop' else num(x.pwf_end,1),num(x.pres,1),
                num(x.qin_mean,1) if cyc else num(x.qin_end,1),num(x.noflow,2) if cyc else 'нет',num(x.back_depth,0),x['sub']]
    t4=table(['скважина','q₀, м³/сут','прежняя схема: остановка','новая схема: исход','длина расчёта, ч','период, мин','Рзаб, атм (пульсации: P5…P95; остановка: мин…макс; иначе в конце)','Рпл, атм','приток, м³/сут (пульсации: средний; иначе в конце)','доля времени без выноса','глубина обратного тока, м','дроблений шага'],[srow(x) for _,x in T4.iterrows()])
    allj=[(j[3],j[4]) for j in B.stopped_jobs()]+[('base',18.)]
    def qs(c,kinds):
        w=T4[(T4.case==c)&T4.kind.isin(kinds)].sort_values('q0');return ', '.join(num(v,0) for v in w.q0) if len(w) else 'нет'
    def left(c):
        w=sorted(q for cc,q in allj if cc==c and not ((T4.case==cc)&(T4.q0==q)).any());return ', '.join(num(v,0) for v in w) if w else 'нет'
    f4=table(['скважина','фонтан прекратился при q₀, м³/сут','установившиеся пульсации при q₀','колебания не установились при q₀','ушёл в другую точку при q₀','расчёт остановлен при q₀','ещё не пересчитано'],
        [[SG.short(c),qs(c,['dead']),qs(c,['cycle']),qs(c,['unsettled']),qs(c,['shift','same']),qs(c,['stop']),left(c)] for c in ORD])
    cnt=T4.kind.value_counts();total=len(B.stopped_jobs())+1
    part=T4[T4.reason=='считается'];V4=variants44()
    ptxt=('Расчёты на штуцерах 14 и 20 мм идут в несколько раз медленнее остальных (шаг часто дробится, см. выводы) и до полной длины не доведены: '+'; '.join(f'{SG.short(x.case)}, q₀ = {num(x.q0,0)}: {num(x.end,0)} ч из {num(x.hours,0)}' for _,x in part.iterrows())+'. Исход для них определён по сохранённому состоянию расчёта по тому же правилу (20 последних полных циклов).\n\n') if len(part) else ''
    def crow(x,ref=None):
        cyc=x.kind in ('cycle','unsettled')
        def dev(a,b):return 'нет' if ref is None or not cyc or ref.kind!='cycle' or not np.isfinite(a-b) else f'{100*(a-b)/b:+.1f}'.replace('.',',')
        return [SG.short(x.case),num(x.q0,0),'400 ячеек, шаг 20 с (основной)' if ref is None else x.variant,KIND[x.kind]+('' if x.reason=='horizon' else f' (не закончен: {num(x.end,0)} ч из {num(x.hours,0)})' if x.reason=='считается' else f' ({x.reason}, {num(x.end,1)} ч)'),
                num(x.period,2) if cyc else 'нет',f'{num(x.p5,2)}…{num(x.p95,2)}' if cyc else num(x.pwf_end,2),num(x.p95-x.p5,2) if cyc else 'нет',dev(x.period,ref.period if ref is not None else 1),dev(x.p95-x.p5,(ref.p95-ref.p5) if ref is not None else 1),num(x.qin_mean,2) if cyc else num(x.qin_end,2),x['sub']]
    vrows=[]
    if len(V4):
        for mk in [k for k in T4.key if k in set(V4.main)]+([MAIN] if MAIN in set(V4.main) and MAIN not in set(T4.key) else []):
            ref=T4[T4.key==mk].iloc[0] if (T4.key==mk).any() else T[T.key==mk].iloc[0];vrows.append(crow(ref))
            for _,x in V4[V4.main==mk].sort_values('key').iterrows():vrows.append(crow(x,ref))
    v4=table(['скважина','q₀, м³/сут','вариант','исход','период, мин','Рзаб: P5…P95 (или в конце), атм','P95 − P5, атм','период против основного, %','размах против основного, %','приток, м³/сут (средний или в конце)','дроблений шага'],vrows) if vrows else ''
    V4.to_csv(D/'variants44.csv',index=False)
    c4=table(['исход','расчётов'],[[KIND[k],int(v)] for k,v in cnt.items()]+[['ещё не пересчитано',total-len(T4)]])
    text=f"""# Шаг 4. Обратный ток жидкости

Вопрос шага: что происходит с неустойчивым режимом после момента, на котором прежняя схема останавливалась («вынос жидкости меньше 1 %», «обратный ток»). Прежняя схема брала жидкость для потока через грань всегда из нижней ячейки, поэтому течение жидкости вниз описать не могла.

**Условия.** {head()}, Рпл = {num(r.pres,2)} атм, стационар: q₀ = 18 м³/сут, Рзаб = {num(r.pwf0,2)} атм (точка C листа S-ref, неустойчива при PI = 1). Возмущение: то же, что в шагах 2 и 3 (Рпл +0,01 атм на первые 10 минут).

**К чему относится результат.** Замыкание Shi и др. (2005) взято без изменений: его формула записана через модуль скорости смеси и рассчитана на встречное течение. Изменена только **численная схема** (выбор ячейки-донора для жидкости) и **граничные условия**. Параметр «остаточная плёнка» это наша численная регуляризация, а не физика и не часть методики Shi. Всё ниже получено в этой численной модели и на реальную скважину без проверки не переносится.

## Что изменено в схеме

1. **Грань между ячейками.** Скорости фаз по-прежнему из замыкания в нижней ячейке: v_g = C0·j + v_d, v_l = (j − a·v_g)/(1 − a). Газ идёт из нижней ячейки. Жидкость: при v_l ≥ 0 из нижней ячейки (как раньше), при v_l < 0 из верхней: j_l = s·exp(−e/s)·v_l, где s доля жидкости в верхней ячейке, e «остаточная плёнка» (по умолчанию 1e-3). При s много больше e это просто s·v_l; при s порядка e сток вниз плавно выключается, и ячейка не высыхает до нуля.
2. **Устье.** Жидкость снаружи не заходит. Если замыкание в верхней ячейке требует v_l < 0, через устье выходит только газ.
3. **Забой.** При Рзаб выше Рпл в пласт уходит смесь состава нижней ячейки по той же линейной IPR.
4. **Шаг по времени.** BDF2 с постоянным шагом, Ньютон на каждом шаге; если Ньютон не сошёлся, шаг повторяется восемью неявными шагами Эйлера по 1/8 шага, а если и это не помогло, то 64 шагами по 1/64 («дробление шага»). Второй уровень дробления добавлен в 4.4; расчёты точки C и её проверки сделаны до этого и в нём не нуждались.
5. **Остановки.** Газосодержание 1, давление перед штуцером выше 149,99 атм, поток газа вниз, отказ Ньютона после дробления.

Переключение донора и условие на устье сглажены на узкой ширине ({B.DELTA:g} кг/(м²·с) и {B.WTOP:g} м/с), чтобы Ньютон сходился. Где обратного тока нет, арифметика совпадает с прежней.

## 4.1. Совпадение с прежней схемой там, где обратного тока нет

В таблице наибольшая по всем шагам разница между рядами новой и прежней схемы (S-ref, 400 ячеек, шаг 20 с).

{t1}
Разница ровно ноль: новая схема на этих расчётах повторяет прежнюю бит в бит.

## 4.2. Точка C базы дальше 132 ч

{{{{fig:back_series|Точка C базы с обратным током жидкости: Рзаб за весь расчёт и последние 4 часа}}}}

{t2}
{{{{fig:back_profiles|Профили по стволу за один цикл (продолжение основного расчёта с {num(P['hour_from'],2)} ч, снимки каждые 2 минуты)}}}}

За показанный цикл ({num(P['period'],1)} мин, {P['snaps']} снимков): доля жидкости в верхней ячейке меняется от {num(P['liq_top_min'],4)} до {num(P['liq_top_max'],3)}; наибольшая скорость жидкости вниз {num(-100*P['jl_min'],1)} см/с на глубине {num(P['jl_min_depth'],0)} м; обратный ток доходит до {num(P['back_depth'],0)} м от устья.

## 4.3. Проверки

{{{{fig:back_checks|Проверки точки C: последние циклы в разных вариантах расчёта}}}}

{t3}
{('**Ещё считаются (в таблице нет):** '+'; '.join(miss)+'.') if miss else ''}
На 200 ячейках точка q₀ = 18 устойчива сама по себе (граница устойчивости зависит от сетки, это известно с шага 1): возмущение затухает, обратного тока нет. Сравнивать с ней размах пульсаций нельзя.

"""
    text+=f"""## 4.4. Расчёты листа S-ref, остановленные прежней схемой

На листе S-ref (шаг 3) из 60 расчётов с неустойчивых точек при PI = 1 прежняя схема остановила 39. Они пересчитаны новой схемой на той же сетке (400 ячеек, шаг 20 с). Длина расчёта: время прежней остановки плюс 240 ч, но не меньше 360 ч.

{ptxt}
{{{{fig:back_range|Неустойчивый участок VLP по S-ref с учётом обратного тока жидкости: исходы расчётов}}}}

{c4}
**Исходы по скважинам** (в каждой строке меняется один параметр относительно базы):

{f4}
**Все пересчитанные точки:**

{t4}
"""
    if v4:text+=f"""## Проверки расчётов 4.4: сетка, шаг, допуск Ньютона, вариант плёнки

Часть точек 4.4 по обе стороны границы «пульсации / фонтан прекратился» повторена на 800 ячейках, с шагом 10 с и с допуском Ньютона ×0,01 (для трёх расчётов, где такой допуск ниже погрешности округления, ещё и ×0,1; см. выводы). «Плёнка rat»: другой вид численной регуляризации стока жидкости вниз из почти сухой ячейки, j_l = s²/(s + e)·v_l вместо s·exp(−e/s)·v_l при том же e = 1e-3 (включается параметром, по умолчанию прежний вид; прежние расчёты воспроизводятся бит в бит). Первая строка каждой группы это основной расчёт (400 ячеек, шаг 20 с), остальные сравниваются с ней.

{v4}
"""
    (HERE/'body.md').write_text(text,encoding='utf8')
    cf=HERE/'conclusions.md';text+=cf.read_text(encoding='utf8') if cf.exists() else ''
    rep=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'![{m[2]}](figures/{m[1]}.png)\n\n*{m[2]}*',text)
    git=re.sub(r'\{\{fig:(\w+)\|([^}]*)\}\}',lambda m:f'*Рисунок «{m[2]}»: `figures/{m[1]}.png` в архиве и в PDF.*',text)
    (HERE/'report.md').write_text(rep,encoding='utf8');(HERE/'README.md').write_text(git,encoding='utf8')
    (HERE/'style.css').write_text('body{font-family:"DejaVu Sans",sans-serif;font-size:8.5pt;line-height:1.35}table{border-collapse:collapse;font-size:7pt;margin:6pt 0}td,th{border:.4pt solid #999;padding:1.5pt 3pt}img{max-width:100%;max-height:158mm;display:block;margin:0 auto}table{width:100%}h2{page-break-after:avoid}p{orphans:3}code{font-size:7.5pt}h1{font-size:15pt}h2{font-size:12pt}h3{font-size:10pt}@page{size:A4 landscape;margin:12mm}')
    subprocess.run(['pandoc','report.md','-f','gfm','-t','html','-s','--metadata','title=DynWell. Шаг 4. Обратный ток жидкости','-c','style.css','-o','report.html'],cwd=HERE,check=True)
    from weasyprint import HTML
    HTML(str(HERE/'report.html')).write_pdf(str(HERE/'DynWell_Step4_Backflow.pdf'));print('step4 ok');return T


if __name__=='__main__':
    T=build();print(T.T.to_string())
