# Как воспроизвести шаг 2b

Из корня проекта, после шага 2 (нужны step2_critical_pi/pi.py, report.py и его data для сравнения с адаптациями):

    python step2b_originals_pi/orig.py all --jobs 4

Стадии по отдельности: base, rbase, tbase, time, other, rother, tother, tsum, report.
Данные в step2b_originals_pi/data, рисунки в figures, отчёт: README.md, report.md, DynWell_Step2b_Originals_PI.pdf.
Раздел «Выводы» лежит в conclusions.md и подставляется при сборке. На 4 ядрах полный расчёт занимает около 45 минут.
Расчёты во времени ограничены 330 с счёта каждый (BUDGET в orig.py); для свободной карты HK88-U этого не хватает, см. отчёт.
