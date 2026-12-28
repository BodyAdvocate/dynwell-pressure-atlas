"""Russian figures for the fixed reference experiment. Run via regimes.py render."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
from scipy.signal import find_peaks

INK='#16354a';SUB='#486478';TEAL='#007868';RED='#be4224';BLUE='#225faa';PUR='#795295';GREY='#667a87'
COL={5:RED,14:TEAL,6:BLUE,15:TEAL,8:PUR,9:RED,10:PUR,11:GREY,12:TEAL,13:TEAL}
LAB={5:'Ishii*',14:'I-fix',6:'Hasan и Kabir*',15:'H-fix',8:'I-BS',9:'H-BS',10:'H-exp',11:'H-150',12:'I-low',13:'H-low'}
def f(x,n=3,sign=False):return (f'{x:+.{n}f}' if sign else f'{x:.{n}f}').replace('.',',').replace('-','−')
def ticks(x,pos):return f'{x:g}'.replace('.',',').replace('-','−')

def draw(out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':SUB,
        'axes.edgecolor':'#98adbb','xtick.color':SUB,'ytick.color':SUB,'axes.spines.right':False,'axes.spines.top':False,
        'axes.titleweight':'bold','pdf.fonttype':42,'axes.titlecolor':INK,'legend.framealpha':.93,'legend.edgecolor':'none'})
    def load(name):return pd.read_csv(out/(name+'.csv'))
    grid,vlp,c,l,t,sect,inv=[load(x) for x in ['grid','vlp','contrast','layers','time','sections','inverse']]
    def prof(k,n=800):return load(f'profile_{k}_{n}')
    def pulse(k):return load(f'pulse_{k}_1600_20')
    def line(k,n):return c[(c.k==k)&(c.N==n)].iloc[0]
    def text(x,y,s,size=11,color=INK,bold=False,**kw):
        return fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',va='top',**kw)
    def start(title,sub,lead):
        nonlocal fig
        fig=plt.figure(figsize=(13.6,9.55),facecolor='white');p=len(names)+1;names.append(title)
        text(.045,.962,'DYNWELL     /     ВЕРТИКАЛЬНАЯ СКВАЖИНА',9,TEAL,True)
        text(.545,.962,'ШАГ 1.1     /     ВЫБОР РЕЖИМА ТЕЧЕНИЯ',9,TEAL,True);text(.954,.963,f'{p:02d}',12,TEAL,True,ha='right')
        text(.045,.908,title,22,INK,True);text(.045,.853,sub,11,SUB);text(.045,.803,lead,13,TEAL,True)
    def ax(x,y,w,h,title,xl,yl):
        a=fig.add_axes([x,y,w,h]);a.set_title(title,loc='left',pad=10,fontsize=12)
        a.grid(color='#dee8ed',lw=.65);a.set_axisbelow(True);a.set(xlabel=xl,ylabel=yl);a.tick_params(labelsize=9)
        for b in [a.xaxis,a.yaxis]:b.set_major_formatter(FuncFormatter(ticks))
        return a
    def cell(i,title,xl,yl):return ax(.095+.457*(i%2),.485-.355*(i//2),.388,.225,title,xl,yl)
    def note(y,head,body):
        text(.05,y,head,13,INK,True);text(.05,y-.035,body,11,SUB,linespacing=1.5)
    def table(y,cols,rows,pos,step=.04):
        for i,row in enumerate([cols]+rows):
            for j,v in enumerate(row):text(pos[j],y-i*step,v,10.3,TEAL if i==0 else INK,i==0 or j==0,ha='left' if not j else 'right')
    def end(footer):
        text(.045,.045,footer,9.3,SUB);name=f'fig{len(names):02d}.png';fig.savefig(out/name,dpi=140);pdf.savefig(fig);plt.close(fig)
    names=[];fig=None;pdf=PdfPages(out/'step1.pdf',metadata={'Title':'DynWell | Первый переход и устойчивость при 20 % воды'})
    # Show the two full histories separately, then compare equal spans on a shared linear scale.
    pa=101325.;windows=(12,36,66);series={k:pulse(k) for k in (14,5)}
    def window(k,h):
        z=series[k];v=z[z.hour.between(h,h+6)];return v.hour.to_numpy(),pa*v.delta_p.to_numpy()
    spans={k:[np.ptp(window(k,h)[1]) for h in windows] for k in series}
    ratio=spans[14][0]/spans[14][-1];growth=spans[5][-1]/spans[5][0]
    start('Одна рабочая точка, разный отклик давления',
          'ГФ 100 м³/м³, вода 20 %, НКТ 62 мм, штуцер 10 мм. Приток 22 ст. м³/сут. Сетка 1 600 ячеек, шаг 20 с. Начальные профили совпадают.',
          f'За последние 6 ч размах у I-fix в {f(ratio,1)} раза меньше, чем с 12 до 18 ч. У Ishii* он в {f(growth,1)} раза больше.')
    for i,k in enumerate((14,5)):
        title='I-fix: затухание' if k==14 else 'Ishii*: рост'
        a=ax(.094+.466*i,.575,.39,.144,title,'','ΔPзаб, Па');a.set_title(title,loc='left',color=COL[k],fontsize=12,pad=10)
        a.plot(series[k].hour,pa*series[k].delta_p,lw=1.15,color=COL[k]);a.set_xlim(0,72);a.set_xticks(range(0,73,12))
        a.set_ylim((-225,145) if k==14 else (-1050,1050));a.set_xlabel('Время, ч',labelpad=1)
    text(.045,.498,'I-fix крупнее. Три отрезка по 6 часов в одном масштабе',13,INK,True)
    text(.95,.496,'Размах = максимум − минимум',10,SUB,ha='right')
    for i,h in enumerate(windows):
        x,y=window(14,h);a=ax(.094+.303*i,.321,.25,.102,'','','ΔPзаб, Па' if i==0 else '')
        a.set_title(f'С {h} до {h+6} ч: {f(spans[14][i],1)} Па',loc='left',color=TEAL,fontsize=11,pad=6)
        a.axhline(0,color='#aec1c8',lw=.7);a.plot(x,y,color=TEAL,lw=1.5);a.set_xlim(h,h+6);a.set_xticks(range(h,h+7));a.set_ylim(-62,62);a.set_yticks([-50,0,50])
    a=ax(.094,.091,.39,.145,'Темп роста ведущей моды','Число ячеек','σ, 1/ч');a.axhline(0,color=INK,lw=1)
    b=ax(.56,.091,.39,.145,'Положительные пики, логарифмическая шкала','Время, ч','ΔPзаб, Па')
    for k in (5,14):
        m=c[c.k==k];a.plot(range(5),m.sigma,color=COL[k],lw=2,label=LAB[k]);a.scatter(range(4),m.sigma.iloc[:4],color=COL[k],s=28,zorder=3)
        a.scatter(4,m.sigma.iloc[-1],facecolor='white',edgecolor=COL[k],lw=2,s=32,zorder=3)
        z=series[k];h=z.hour.values;v=pa*z.delta_p.values;p=find_peaks(v,distance=144)[0];p=p[(h[p]>2)&(v[p]>0)]
        b.semilogy(h[p],v[p],'.-',lw=1.35,ms=3.5,color=COL[k],label=LAB[k])
    a.set_xticks(range(5),['200','400','800','1 600','3 200']);a.legend(loc='lower right',ncol=2,fontsize=8.5)
    b.set_yticks([3,10,30,100,300,1000],['3','10','30','100','300','1 000']);b.set_xlim(0,72);b.set_ylim(2.2,1450);b.set_xticks(range(0,73,12));b.legend(loc='lower left',fontsize=8.5)
    end('В I-fix вес второго перехода фиксирован. Вверху шкалы разные. Пустые точки: 32 моды около нуля. Остальные точки: полный спектр.')

    start('Где возникает чувствительность к весу',
          'В Ishii* при α от 0,50 до 0,70 меняется вес между формулами дрейфа. Эта граница задана в проекте, не по карте авторов.',
          'При 800 ячейках вес отличен от нуля в 26 верхних ячейках. Это 81,25 м из 2 500 м ствола.')
    z=prof(5);z=z[z.depth<=122];s=np.clip((z.alpha-.5)/.2,0,1);u=s*s*(3-2*s)
    a=cell(0,'Газосодержание у устья','Газ в сечении, %','Глубина, м');a.plot(z.alpha*100,z.depth,color=INK,lw=2)
    a.axvline(50,color=RED,ls='--');a.set_ylim(120,0);a.axhspan(0,81.25,color=TEAL,alpha=.08)
    a=cell(1,'Вес второй формулы дрейфа','Вес, %','Глубина, м');a.plot(100*u,z.depth,color=PUR,lw=2);a.set_ylim(120,0);a.axhspan(0,81.25,color=TEAL,alpha=.08)
    a=cell(2,'Если фиксировать вес от устья вниз','Длина участка фиксации, м','Темп отслеживаемой моды, 1/ч');a.axhline(0,color=INK,lw=1)
    for (n,r),color in zip(l.groupby('N'),[GREY,BLUE,TEAL,PUR]):a.plot(r.thickness,r.sigma32,label=str(n),lw=2,color=color)
    a.legend(fontsize=8.5,ncol=2,loc='upper right');a.set_ylim(-.11,.065)
    a=cell(3,'Чувствительность потока газа при заданной j','∂jг / ∂α, м/с','Глубина, м')
    V=(9.81*z.s*(z.L-z.R)/z.L**2)**.25;T=.35*np.sqrt(9.81*.062*(1-z.y))
    a.plot(z.vg+z.alpha*(np.sqrt(2)*V-T)*6*s*(1-s)/.2,z.depth,lw=2,color=RED,label='Ishii*');a.plot(z.vg,z.depth,lw=2,ls='--',color=TEAL,label='I-fix')
    a.set_ylim(120,0);a.legend(loc='lower right',fontsize=9)
    end('Слева внизу использованы 32 моды. Место пересечения нуля меняется с сеткой. Справа свойства фаз и j фиксированы, это не критерий устойчивости.')

    start('Как меняется газосодержание при смене формулы',
          'Отдельное сечение. D 62 мм, ρж 800 и ρг 40 кг/м³, γ 0,025 Н/м, jж 0,09 м/с. На оси X приведённая скорость газа.',
          'При жёстком переключении I-BS доля газа падает с 30,0 до 19,5 %. У H-BS она падает с 25,0 до 21,9 %.')
    for i,ks in enumerate([(5,8),(6,9,10)]):
        for r in [0,1]:
            a=cell(2*r+i,('Ishii' if not i else 'Hasan и Kabir')+(' | градиент' if r else ' | газосодержание'),'jг, м/с','Градиент, кПа/м' if r else 'α, %')
            for k in ks:
                d=sect[sect.law==('I*' if k==5 else 'H*' if k==6 else LAB[k])];y=d.grad/1000 if r else d.alpha*100
                branches=[d.ratio<=1,d.ratio>1] if k in (8,9) else [d.ratio>0]
                for j,m in enumerate(branches):a.plot(d.jg[m],y[m],color=COL[k],label=LAB[k] if not j else None,lw=1.9,ls='--' if k==10 else '-')
            a.axvline(d.jg_crit.iloc[0],ls=':',color=GREY);a.legend(fontsize=8.5,loc='lower left' if r else 'upper left')
    end('BS: только первая смена ветви. Вертикальный пунктир обозначает её расходную границу. Градиент вычислен по общей модели с трением Churchill.')

    start('Почему плавная формула не гарантирует один ответ',
          'H-exp, глубина 593,75 м на сетке 200. При фиксированных свойствах, G = 81,489 кг/(м²·с) и α = 0,25352 ищется jг.',
          'Одни и те же запас газа и массовый поток допускают три положительных решения для jг в этом сечении.')
    z=prof(10,200).iloc[152];roots=[z.jg_1,z.jg_2,z.jg_3]
    a=cell(0,'Обратная задача в одном сечении','jг, м/с','Доля газа α, %');a.plot(inv.jg,100*inv.alpha,color=PUR,lw=2);a.axhline(100*z.alpha,lw=1,ls='--',color=INK)
    a.scatter(roots,[100*z.alpha]*3,color=RED,zorder=4);a.set_xlim(.108,.125);a.set_ylim(24.94,25.6)
    a=cell(1,'Нули уравнения jг − α(C₀ j + vd) = 0','jг, м/с','Невязка, мм/с');a.plot(inv.jg,inv.residual*1000,color=PUR,lw=2);a.axhline(0,color=INK,ls='--',lw=1)
    a.scatter(roots,[0]*3,color=RED,zorder=4);a.set_xlim(.108,.125);a.set_ylim(-1,1)
    note(.375,'Это не три рабочих дебита скважины',
         'Корни jг равны 0,11116, 0,11321 и 0,12199 м/с. В найденном стационарном профиле используется второй.\nУ других корней меняется расход жидкости в том же сечении. Общий массовый поток остаётся неизменным.')
    note(.215,'Проверка при измельчении сетки',
         'Три корня обнаружены в 4 из 200, 8 из 400 и 16 из 800 ячеек. На каждой сетке они занимают 50 м ствола.\nПоэтому H-exp не присвоен знак устойчивости. Выбирать удобный корень для каждого шага нельзя.')
    end('H-exp воспроизводит проверенный пример усреднения скоростей. Это не полная корреляция 2010 года и не доказательство неоднозначности всех её версий.')

    start('Что видно на характеристике подъёма',
          'Две семьи вариантов на сетке 800 ячеек. Шаг по дебиту 0,125 ст. м³/сут. Внизу показан профиль при 22 ст. м³/сут.',
          'Близкие забойные давления не означают, что распределение свободного газа совпадает по глубине.')
    for i,ks in enumerate([(5,12,8),(6,10,9)]):
        a=cell(i,('Ishii' if not i else 'Hasan и Kabir')+' | VLP','Жидкость, ст. м³/сут','Pзаб, атм абс.')
        b=cell(2+i,'Газ в верхней части ствола','α, %','Глубина, м')
        for k in ks:
            d=vlp[(vlp.k==k)&(vlp.N==800)];z=prof(k);z=z[z.depth<=1100];raw=k in (8,9)
            a.plot(d.q,d.pwf,'o' if raw else '--' if k==12 else '-',ms=2.7,lw=2,color=COL[k],label=LAB[k]);
            b.plot(z.alpha*100,z.depth,'.' if raw else '--' if k in (12,10) else '-',ms=2.4,lw=1.8,color=COL[k],label=LAB[k])
        a.axvline(22,ls=':',color=SUB);a.legend(loc='upper right',fontsize=8.5);a.set_xlim(17.9,26.1);b.legend(loc='lower right',fontsize=8.5);b.set_ylim(1100,0)
    end('Жёсткие ветви показаны точками без интерполяции. Пропуск означает отсутствие согласованного численного решения, а не прекращение фонтанирования.')

    start('Что можно сравнивать по знаку устойчивости',
          'При каждом q пластовое давление подобрано по линейной IPR. В парах со знаком * и fix совпадают также Pпл и все запасы.',
          'У Hasan и Kabir* фиксация второго веса не меняет знак. У Ishii* на мелких сетках меняет.')
    rows=[]
    for k in (5,14,12,8,6,15,13,9,11,10):
        d=(c if k in (14,15) else grid);d=d[d.k==k].set_index('N');v=d.loc[800]
        rows.append([LAB[k],f(v.pwf)]+[f(d.loc[n].sigma,4,True) if k!=10 else 'нет' for n in [200,400,800]]+[f(v.period,1) if k!=10 else 'нет'])
    table(.733,['Вариант','Pзаб, атм¹','σ при 200','σ при 400','σ при 800','T, мин¹'],rows,[.055,.34,.49,.63,.77,.93],.035)
    text(.055,.337,'¹ На 800 ячейках. Темпы σ даны в 1/ч, T определён по мнимой части ведущей пары. Значения BS и H-150 условны.',9.8,SUB)
    note(.284,'Что фиксировалось',
         'fix сохраняет начальный вес второго перехода. low отключает этот переход и требует нового стационара.\nBS оставляет две ветви, выбранные по приведённым скоростям. H-150 заменяет 1,53 на 1,50 в H-BS.\nУ резких переключений спектр относится только к выбранной расстановке ветвей, а не к движению их границы.')
    end('В опытах I-BS и H-BS каждый принятый шаг сохранял исходный выбор ветви. Режимы выше первой границы у Hasan и Kabir отдельно не выбирались.')

    start('Проверка численного результата',
          'Импульс Pпл равен 0,01 sin²(πt/600) атм в первые 600 с. Далее Pпл постоянно. q определяется по IPR с PI = 1 ст. м³/(сут·атм).',
          'Выполнен 31 расчёт по 72 ч. Для пары Ishii* и I-fix знак проверен по пикам давления.')
    rows=[]
    for r in load('fits').itertuples():
        d=t[(t.k==r.k)&(t.dt==r.dt)&(t.N==r.N)].iloc[0]
        rows.append([LAB[r.k],str(r.N),str(r.dt),f(r.sigma,5,True),f(r.fit,5,True),f(d['tail'],7)])
    table(.722,['Вариант','Ячеек','Шаг, с','σ спектр','σ по пикам','Размах, атм'],rows,[.05,.295,.408,.56,.74,.94],.0345)
    text(.05,.468,'Наклон логарифма положительных максимумов от 12 до 65 ч, 1/ч. Размах за последние шесть часов, без нормировки.',9.8,SUB)
    note(.411,'Как считался спектр',
         'Приведённая скорость газа введена отдельной алгебраической переменной. После линеаризации она исключена.\nДля Ishii* и I-fix до 1 600 ячеек проверен полный спектр. На 3 200 отслеживались 32 моды около нуля.\nМаксимальное расхождение с исходным кодом по σ для двух контролей на сетках до 800 меньше 0,000001 1/ч.')
    note(.223,'Где согласование ветвей не сошлось',
         'Из 1 040 точек VLP получено 1 032. У восьми пропусков проверено по пять соседних положений границы.\nНапример, в I-BS при 21,25 ст. м³/сут на сетке 200 задание 54 ячеек второй ветви даёт 55, а задание 55 даёт 54.')
    end('Максимальная относительная ошибка компонентного баланса за 31 опыт менее 2·10⁻⁹. Окончание опыта не означает выхода на предельный цикл.')

    start('Какие формулы проверены',
          'Расчёт относится к восходящему потоку. Скважина 2 500 м, температура от 90 до 30 °C, давление после штуцера 10 атм абс.',
          'Проверен переход от пузырьковой ветви к формуле пузыря Тейлора. Полные авторские модели не заявлены.')
    note(.724,'Разделение методик',
         'В I-BS взяты законы дрейфа Ishii и граница α = 0,30 из работы Mishima и Ishii в расходной форме.\nH-BS использует порог 0,25 и коэффициент 0,345 для снаряда. В H-exp проверено экспоненциальное усреднение.\nВ примере SPE 121351 получилось α = 0,30677 против 0,3067 у авторов. Проверено одно сечение, а не вся методика.')
    note(.546,'Что общее и что ограничивает вывод',
         'Свойства из unfpy 0.2.5. Трение Churchill, штуцер типа Sachdeva, раздельные балансы компонентов, импульс смеси.\nНет противотока и конвективного ускорения. Газ из воды не выделяется. Используется численная диффузия.\nУ забоя отношение плотностей выше 0,16. Это экстраполяция. Проверки не заменяют измерения или сравнение с OLGA.')
    text(.05,.36,'Работы и точные места для сверки',13,INK,True)
    refs=[('Ishii, ANL-77-47 (1977). Дрейф','https://www.osti.gov/servlets/purl/6871478'),('Hibiki (2019). Формулы 11 по 14','https://doi.org/10.1007/s42757-019-0009-y'),('Mishima и Ishii (1984). Критерии перехода','https://doi.org/10.1016/0017-9310(84)90142-x'),('Chen и Hibiki (2026). Формулы 1 и 2','https://doi.org/10.1016/j.ijheatmasstransfer.2026.128667'),('Hasan и Kabir (1988). Формулы 1, 2 и 28','https://doi.org/10.2118/15138-pa'),('Hasan и Kabir. Пример SPE 121351','https://www.academia.edu/92198273/Modeling_two_phase_fluid_and_heat_flows_in_geothermal_wells'),('Lee (2022). Формула 52','https://doi.org/10.31390/gradschool_dissertations.5848'),('Исходный атлас и подробная методика','https://github.com/BodyAdvocate/dynwell-pressure-atlas')]
    for i,(label,url) in enumerate(refs):text(.05+.47*(i//4),.31-.046*(i%4),label,10.8,BLUE,url=url)
    end('Ссылки открываются по нажатию. Исходные уравнения, поправки, ограничения и команды воспроизведения приведены в step1/README.md.')
    pdf.close();md=['# DynWell. Выбор режима и устойчивость при 20 % воды','',
        'При одинаковом начальном состоянии Ishii\\* даёт рост, а фиксация второго веса даёт затухание на сетках 800 и 1 600. Это чувствительность модели, не промысловый прогноз.','',
        '[Скачать PDF](step1.pdf) · [Методика](../step1/README.md)','']
    for i,title in enumerate(names,1):md.extend([f'## {title}',f'![{title}](fig{i:02d}.png)',''])
    (out/'README.md').write_text('\n'.join(md),encoding='utf-8')
