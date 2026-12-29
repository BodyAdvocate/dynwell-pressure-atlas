"""Figures and PDF from the accepted samples. Call with python verify.py render."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter,MaxNLocator
import numpy as np
import pandas as pd


def draw(out,series):
    def read(f):return pd.read_csv(out/(f+'.csv'))
    z=read('runs').set_index('key');c=read('cycles');s=read('spans');u=read('contact');v=read('profiles')
    dark='#122F46';gray='#48647A';ink='#194B81';teal='#007566';red='#BE4321';gold='#926508';line='#D4E2EB'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':dark,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#9DB3C3','axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.titleweight':'bold','axes.titlecolor':dark,
        'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,'legend.frameon':False,'pdf.fonttype':42})
    def fmt(x,n=2):return f'{x:.{n}f}'.replace('.',',').replace('-','−') if np.isfinite(x) else 'нет'
    def num(x,pos):return f'{x:g}'.replace('.',',').replace('-','−')
    def text(x,y,msg,size=11,col=dark,bold=False,align='left'):
        return fig.text(x,y,msg,fontsize=size,color=col,ha=align,va='center',weight='bold' if bold else 'normal')
    def page(i,title,subtitle):
        nonlocal fig,pg
        pg=i;fig=plt.figure(figsize=(13.6,9.4),facecolor='white')
        text(.046,.958,'DYNWELL     /     ПРОВЕРКА РЕШАТЕЛЯ     /     1.2',10,teal,True);text(.955,.958,f'{i:02d}    /    06',10,gray,True,'right')
        text(.045,.897,title,22,dark,True);text(.046,.843,subtitle,11.5,gray)
    def graph(j,y,h,title,xlabel,ylabel):
        a=fig.add_axes([.092+.473*j,y,.385,h]);a.set_title(title,loc='left',fontsize=12.3,pad=11)
        a.set_xlabel(xlabel);a.set_ylabel(ylabel);a.set_axisbelow(True);a.grid(color=line,lw=.7)
        a.yaxis.set_major_formatter(FuncFormatter(num));a.xaxis.set_major_formatter(FuncFormatter(num));a.xaxis.set_major_locator(MaxNLocator(6));return a
    def table(y,xs,headers,rows,step=.042):
        for i,line0 in enumerate([headers]+rows):
            y0=y-step*i
            fig.add_artist(plt.Rectangle((.045,y0-step*.48),.91,step*.96,transform=fig.transFigure,facecolor=dark if not i else ('#EFF5F9' if i%2 else 'white'),edgecolor='none',zorder=-1))
            for j,(x,item) in enumerate(zip(xs,line0)):text(x,y0,str(item),10.8,'white' if not i else dark,not i or not j)
    def close(msg):
        text(.046,.041,msg,10.2,gray);fig.savefig(out/f'page{pg}.png',dpi=150);pdf.savefig(fig);plt.close(fig)
    def win(a,k,col,name,factor=1.):
        d=s[s.key==k];a.plot(d.end_h,d.span*factor,lw=2,color=col,label=name)
        a.plot(d.end_h.iloc[-1],d.span.iloc[-1]*factor,'o',ms=4,color=col)
    fig=pg=None;pdf=PdfPages(out/'solver_check.pdf',metadata={'Title':'DynWell. Проверка роста и затухания колебаний'})
    page(1,'У Shi размах стабилизировался, у Ishii* продолжал расти',
         'Один импульс пластового давления на 10 минут. Ниже показаны разные условия скважины, а не только разные законы скольжения.')
    for j,(k,col,title,sub) in enumerate([('I16',red,'Ishii*   /   22 ст. м³/сут   /   20 % воды','1 600 ячеек, штуцер 10 мм. Достигнута граница модели.'),
                                        ('Sp2',teal,'Shi с Fv   /   119 ст. м³/сут   /   без воды','200 ячеек, штуцер 20 мм. Конечная форма повторяется.')]):
        r=z.loc[k];d=series(k);t=r.end;b=c[c.key==k];a=graph(j,.538,.220,title,'Время от начала опыта, ч','Размах за цикл, атм')
        a.plot(b.end,b.span,color=col,lw=2.25);a.scatter(b.end.iloc[-1],b.span.iloc[-1],s=36,color=col,clip_on=False,zorder=4)
        a.set(xlim=(0,t),ylim=(0,12));a.set_xticks([0,48,96,144,192,240] if not j else [0,24,48,72,96,120,144,168]);a.set_yticks([0,3,6,9,12])
        a.axvline(72,ymax=.69,color=gray,ls=':',lw=1.1);a.text(72+3,8.7,'72 ч',fontsize=10,color=gray)
        a.text(.015,.87,('Последний полный цикл: '+fmt(r.last_cycle) if not j else 'Среднее за 20 циклов: '+fmt(r.last20))+' атм',transform=a.transAxes,color=col,weight='bold',fontsize=11)
        m=d.hour>=t-6;a=graph(j,.184,.193,'Последние 6 часов расчёта','Время от начала опыта, ч','Pзаб − Pнач, атм')
        a.plot(d.hour[m],d.delta_p[m],color=col,lw=1.9);a.set(xlim=(t-6,t),ylim=(-7.5,7.5));a.set_yticks([-6,-3,0,3,6]);a.xaxis.set_major_locator(MaxNLocator(6,integer=True))
        text(.076+.474*j,.090,sub,10.5,col,True)
    close('Размах равен максимуму минус минимум. Сверху показаны полные циклы между соседними максимумами, снизу исходные ряды с шагом 20 с.')

    page(2,'Ishii*. Время выхода зависит от сетки',
         'Глубина 2 500 м, ГФ 100 ст. м³/ст. м³ нефти, вода 20 %, НКТ 62 мм, штуцер 10 мм. Начальный дебит 22 ст. м³/сут.')
    a=graph(0,.495,.264,'Ishii* при изменении сетки','Конец интервала, ч','Размах за 6 ч, атм')
    for k,col in zip(['I4','I8','I16','I32'],[teal,ink,red,gold]):win(a,k,col,str(z.at[k,'N']))
    a.set_yscale('log');a.legend(loc='lower left',ncol=2,fontsize=9.2);a.set(xlim=(0,480),ylim=(1.e-5,20));a.set_xticks(np.arange(0,481,96))
    a=graph(1,.495,.264,'Один и тот же начальный профиль, 1 600 ячеек','Конец интервала, ч','Размах за 6 ч, атм')
    for k,col,l in [('I16',red,'Ishii*'),('F16',teal,'I-fix')]:win(a,k,col,l)
    a.set_yscale('log');a.legend(loc='lower left',fontsize=10);a.set_xlim(0,336);a.set_xticks(np.arange(0,337,56))
    rows=[]
    for k in ['I4','I8','I16','I32']:
        r=z.loc[k];rows.append([str(int(r.N)),fmt(r.sigma,5),fmt(r.slope,5),fmt(r.first1,1),fmt(r.end,2),'вынос к нулю' if r.reason=='outside' else 'затухание'])
    table(.358,[.055,.166,.314,.464,.632,.776],['Ячеек','σ спектр, 1/ч','σ пики, 1/ч','1 % притока, ч','Конец, ч','Наблюдение'],rows)
    text(.047,.125,'На 400 ячейках колебания затухают. На более мелких сетках рост сохраняется, но его темп меняется.',12,dark,True)
    text(.047,.084,'В I-fix зафиксирован только второй вес интерполяции. Приток, давление и фазовые скорости продолжают меняться.',11,gray)
    close('σ по пикам оценена с 12 до 65 ч. Спектр полный до 1 600 ячеек включительно. Для 3 200 проверены 32 ближайшие к нулю моды. Шаг 20 с.')

    page(3,'На устье почти нет выноса жидкости, но приток сохраняется',
         'Ishii*, 1 600 ячеек, шаг 20 с. Время отсчитывается от начала опыта. Последний шаг повторён с более мелким делением.')
    d=series('I16');r=z.loc['I16'];sub=d[d.hour>=r.end-3];a=graph(0,.501,.26,'Расходы жидкости за последние 3 часа','Время, ч','Расход, ст. м³/сут')
    for l,col,name in [('qout',red,'На устье'),('qin',ink,'Из пласта')]:a.plot(sub.hour,sub[l],color=col,label=name,lw=2)
    a.set(xlim=(sub.hour.iat[0],r.end),ylim=(0,55));a.legend(loc='upper left',ncol=2,fontsize=10)
    a=graph(1,.501,.26,'Скорость жидкости в верхних 100 м','Глубина от устья, м','Скорость, м/с')
    g=v[(v.key=='I16')&(v.depth<=100)];a.plot(g.depth,g.vl,'o-',lw=1.7,ms=2.5,color=red);a.set_xlim(0,100);a.set_ylim(bottom=0)
    a.text(.04,.9,'Последний основной шаг',transform=a.transAxes,color=gray,fontsize=10)
    rows=[];safe=u[(u.step_s==.25)&(u.accepted==1)].set_index('key')
    for k,tol in [('I16','обычный'),('I16t','строже в 100 раз'),('I16d','обычный')]:
        r=z.loc[k];b=safe.loc[k];rows.append([str(int(r['dt'])),tol,fmt(r.end,3),fmt(r.span6,3),fmt(b.qin,3),fmt(b.qout,4)])
    table(.364,[.055,.158,.36,.515,.686,.819],['Шаг, с','Допуск','Конец, ч','Размах, атм','Приток','Вынос'],rows)
    b=safe.loc['I16'];text(.047,.181,'Последний допустимый подшаг: газ движется вверх со скоростью '+fmt(b.gas_top,3)+' м/с. Жидкость почти неподвижна.',11.7,dark,True)
    text(.047,.139,'На следующем пробном шаге расход жидкости меняет знак. Шаг отклонён. В модели нет противотока.',11.4,gray)
    text(.047,.098,'Это ограничение расчёта. Нельзя заключить, что скважина остановилась или что произошёл физический реверс.',11.4,gray)
    close('Конец и размах за 6 ч относятся к основному ряду. Расходы в ст. м³/сут даны на последнем допустимом подшаге 0,25 с. Подробности в contact.csv.')

    page(4,'Shi с Fv. Два возмущения привели к одной форме колебаний',
         'НКТ 62 мм, штуцер 20 мм, ГФ 100, без воды, дебит 119 ст. м³/сут. Размах и период усреднены по последним 20 полным циклам.')
    a=graph(0,.514,.242,'Выход на повторяющийся размах','Время, ч','Размах за цикл, атм')
    for k,col,name in [('Sm2',ink,'Начальная мода'),('Sp2',teal,'Импульс давления')]:
        d=c[c.key==k];a.plot(d.end,d.span,color=col,label=name,lw=2);a.scatter(z.at[k,'confirmed'],z.at[k,'last20'],s=40,color=col,edgecolor='white',zorder=3)
    a.set(xlim=(0,168),ylim=(0,12.2));a.set_xticks(np.arange(0,169,24));a.legend(loc='upper left',fontsize=9.4)
    a=graph(1,.514,.242,'Средний цикл при импульсе, 200 ячеек','Доля периода от максимума','Pзаб, атм абс.')
    waves=read('waves');w=waves[waves.key=='Sp2'];a.plot(np.r_[w.phase,1],np.r_[w.pwf,w.pwf.iat[0]],lw=2.35,color=teal);a.set(xlim=(0,1),ylim=(134,148))
    rows=[]
    for k,label in [('Sp2','Импульс'),('Sm2','Мода'),('Sp2t','Допуск / 100'),('Sp2d','Шаг / 2'),('Sp4','Сетка × 2'),('Sp8','Сетка × 4')]:
        r=z.loc[k];rows.append([label,str(int(r.N)),str(int(r['dt'])),fmt(r.last20,4),fmt(r.T20,3),fmt(r.confirmed,1),fmt(100*r.score40,3)])
    table(.392,[.055,.225,.336,.443,.598,.747,.869],['Опыт','Ячеек','Шаг, с','Размах, атм','Период, мин','20 циклов, ч','40, %'],rows,.039)
    text(.047,.100,'Точки слева показывают время подтверждения 20 циклов. Последняя колонка даёт худший показатель за 40 циклов при пороге 1 %.',10.9,gray)
    close('Проверяются разброс размаха, периода, среднего давления и отличие формы от среднего цикла. Давление не нормируется по амплитуде.')

    page(5,'I-fix. Малый остаточный сигнал зависел от решателя',
         'Одинаковый импульс, 1 600 ячеек и шаг 20 с. Менялось только условие принятия шага при малой невязке прогноза.')
    a=graph(0,.504,.25,'Размах забойного давления','Конец интервала, ч','Размах за 6 ч, Па')
    for k,col,l in [('F16o',red,'Раньше'),('F16',teal,'С поправкой')]:win(a,k,col,l,101325)
    a.set_yscale('log');a.set_xlim(0,336);a.set_xticks(np.arange(0,337,56));a.legend(loc='lower left',fontsize=9.5)
    a=graph(1,.504,.25,'Шаги без поправки в прежней схеме','Конец интервала, ч','Доля шагов за 6 ч, %')
    d=series('F16o');skips=(d.iters.values[1:]==0).reshape(-1,1080);xe=np.arange(1,len(skips)+1)*6
    a.bar(xe,skips.mean(axis=1)*100,width=5.1,color=red);a.set_xlim(0,342);a.set_ylim(bottom=0);a.set_xticks(np.arange(0,337,56))
    rows=[]
    for k,l in [('F16o','Прежняя схема'),('F16','С поправкой'),('F8','Сетка 800'),('F8d','Сетка 800, шаг / 2'),('F8t','Сетка 800, допуск / 100')]:
        r=z.loc[k];rows.append([l,str(int(r.end)),str(int(r.zero)),fmt(r.slope,5),fmt(r.span6*101325,7)])
    table(.376,[.055,.334,.462,.639,.782],['Опыт','Время, ч','Без поправки','σ пики, 1/ч','Размах за 6 ч, Па'],rows,.041)
    text(.047,.111,'У I-fix поправка устранила ложное плато. При росте после импульса у Ishii* и Shi допуск и раньше требовал поправки.',11.2,dark,True)
    close('Показан размах в конце каждого опыта. σ оценена по положительным пикам с 12 до 65 ч. Метка «без поправки» относится только к принятым шагам.')

    page(6,'Как проверяли численный результат',
         'Вертикальная скважина 2 500 м. Давление после штуцера 10 атм абс. Температура от 90 °C на забое до 30 °C на устье.')
    def para(y,name,lines):
        text(.046,y,name,14,teal,True)
        for i,t in enumerate(lines):text(.047,y-.046-.037*i,t,11.2,dark)
    para(.762,'Начальное состояние и возмущение',[
        'Линейная IPR с PI = 1 ст. м³/(сут·атм). Для заданного дебита на каждой сетке заново находили стационар и пластовое давление.',
        'На первых 600 с к давлению добавляли 0,01 sin²(πt/600) атм, затем добавка равнялась нулю. Приток менялся по IPR.',
        'Опыт по моде начинается с отклонения притока на 0,01 ст. м³/сут без импульса давления. В двух контрольных опытах импульса нет.'])
    para(.574,'Один изменённый критерий',[
        'Раньше шаг можно было принять по невязке прогноза без коррекции. Теперь требуется хотя бы одна поправка Ньютона.',
        'Баланс компонентов, PVT из unfpy 0.2.5, импульс смеси и законы скольжения прежние. Первый шаг неявный Эйлер, следующие BDF2.',
        'Максимальная ошибка баланса относительно исходного запаса компонента по серии: '+fmt(1e9*z.budget.max(),3)+' × 10⁻⁹.'])
    para(.386,'Что означает повторяемость',[
        'Учитывались 20 последовательных полных циклов со средним размахом не меньше 0,02 атм. Критерий должен сохраняться до конца.',
        'Разброс периода и размаха не выше 1 % их средних. Разброс среднего давления и максимальное СКО формы не выше 1 % размаха.',
        'На цикл приходится 256 фазовых отсчётов. Отдельно проверены последние 40 циклов. Это не доказательство предельного цикла.'])
    para(.198,'Пределы вывода',[
        'Ishii* использует переходы проекта, а не полную авторскую методику. Модель допускает только совместное движение фаз вверх.',
        'Устойчивость относится к этой дискретной постановке. Верификация по промысловым данным и OLGA не проводилась.'])
    close('Численные ряды, профили, критерии и команды воспроизведения приведены в комплекте. Порог отклонения притока на 1 % не останавливает расчёт.')
    pdf.close()
