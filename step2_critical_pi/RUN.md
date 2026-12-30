# Как воспроизвести шаг 2

Из корня проекта (рядом с atlas.py и compare.py), unfpy 0.2.5 установлен из dependency/unfpy:

    python step2_critical_pi/pi.py all --jobs 4

Стадии по отдельности: selftest, map, verify, fixed, refine, time, report. Результаты в step2_critical_pi/data,
рисунки в step2_critical_pi/figures, отчёт: README.md, report.md, DynWell_Step2_Critical_PI.pdf.
Текст раздела «Выводы» лежит в conclusions.md и подставляется в отчёт при сборке.
Полный пересчёт на 4 ядрах занимает около 1,5 часа; готовые файлы стадий не пересчитываются.
