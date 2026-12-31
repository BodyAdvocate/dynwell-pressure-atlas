# Шаг 5: как пересчитать

Все команды из корня репозитория. Нужны результаты шага 4 (`step4_backflow/data/prof_chk_base_q21_400.npz`, `prof_base_q18_400.npz`) только для проверки 5.2.

```
python step5_choke_ramp/ramp.py map --jobs 4 --mesh 400        # 5.1 рабочие точки по диаметру штуцера, около 1,5 мин
python step5_choke_ramp/ramp.py crit --jobs 2 --mesh 400,200   # критический диаметр, около 1 мин
python step5_choke_ramp/ramp.py crit --jobs 1 --mesh 800       # то же на 800 ячейках, 10...15 мин на одно пластовое давление
python step5_choke_ramp/ramp.py check --jobs 2                 # 5.2 совпадение с шагом 4 при постоянном диаметре, около 1 мин
python step5_choke_ramp/queue5.py --jobs 4                     # 5.3, 5.4 все опыты из exps.py (или имена через пробел)
python step5_choke_ramp/report5.py sum                         # сводка исходов: data/summary.csv, data/closing.csv
python step5_choke_ramp/concl5.py                             # выводы conclusions.md по таблицам
python step5_choke_ramp/report5.py all                         # рисунки, README.md, PDF
```

Опыты описаны в `exps.py`: закон d(t) задан строкой `часы:мм,...`; `!` перед диаметром значит скачок за 1 мин.
Каждый опыт считается отдельным процессом (`ramp.py one --spec имя`), состояние сохраняется раз в минуту в `data/ck_<имя>.npz`,
повторный запуск продолжает с этого места. Готовый расчёт: `data/prof_<имя>.npz` (ряды: час, Рзаб, Руст, приток, вынос, число ячеек
с обратным током, наибольшее газосодержание и другие, последним столбцом диаметр штуцера; снимки поля состояния раз в час).

Время счёта на одном ядре: без пульсаций около 3 ч модели в секунду, с пульсациями и обратным током 10...25 ч модели в минуту (сетка 400).

Файлы: `ramp.py` (карта, критический диаметр, расчёт во времени), `exps.py` (список опытов), `queue5.py` (очередь),
`report5.py` (сводка, рисунки, отчёт), `concl5.py` (выводы: текст в коде, числа подставляются из `data/summary.csv`, `data/closing.csv`,
`data/crit_30.csv`, `data/map_30_400.csv`, `data/check.csv`), `conclusions.md` (результат `concl5.py`).
