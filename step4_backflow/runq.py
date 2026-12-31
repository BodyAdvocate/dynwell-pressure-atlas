"""Шаг 4. Очередь расчётов, устойчивая к аварийному завершению процесса.

Каждый расчёт идёт отдельным процессом. Если процесс упал (например, ошибка сегментации в SuperLU),
этот расчёт продолжается с последнего сохранённого состояния ck_<key>.npz, остальные расчёты не затрагиваются.
Запуск из корня репозитория:
    python step4_backflow/runq.py queue --jobs 4 --spec "choke14:30:400:20:1:exp:0;choke20:24:400:20:1:exp:0"
Формат --spec тот же, что у стадии spec в back.py. Журнал: step4_backflow/data/runq.log.
С ключом --dump матрица перед каждым разложением пишется в /dev/shm; после падения последняя матрица
копируется в data/crash_<key>_<номер>.npz (для разбора причины падения). На результат расчёта это не влияет.
"""
import os,sys,subprocess,time,shutil,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;DATA=HERE/'data'


def worker(item,dump):
    import faulthandler;faulthandler.enable()
    sys.path.insert(0,str(HERE));import numpy as np,back as B
    j=B.spec_jobs(item)[0];B.OUT.mkdir(exist_ok=True)
    if dump:
        real=B.splu;path=f'/dev/shm/dw_{j[0]}.npz'
        def spy(Am):
            np.savez(path,data=Am.data,indices=Am.indices,indptr=Am.indptr);return real(Am)
        B.splu=spy
    B.timerun(j)


def steps(key):
    import numpy as np
    try:return int(np.load(DATA/f'ck_{key}.npz')['t'])
    except Exception:return -1


def one(a):
    item,key,dump,maxfail=a;n=0;log=DATA/'runq.log'
    while not (DATA/f'prof_{key}.npz').exists() and n<maxfail:
        r=subprocess.run([sys.executable,str(HERE/'runq.py'),'worker','--spec',item]+(['--dump'] if dump else []),capture_output=True,text=True,cwd=str(ROOT))
        stamp=time.strftime('%H:%M:%S',time.gmtime())
        if r.returncode:
            n+=1;src=Path(f'/dev/shm/dw_{key}.npz')
            if dump and src.exists() and n<=5:shutil.copy(src,DATA/f'crash_{key}_{n}.npz')
            tail=' | '.join(r.stderr.strip().splitlines()[-6:])[:600]
            with open(log,'a') as f:f.write(f'{stamp} сбой {key} номер {n} код {r.returncode} шагов в ck {steps(key)} :: {tail}\n')
        else:
            with open(log,'a') as f:f.write(f'{stamp} {r.stdout.strip()}\n')
    return key


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage');ap.add_argument('--spec',default='');ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--dump',action='store_true');ap.add_argument('--maxfail',type=int,default=60);args=ap.parse_args()
    if args.stage=='worker':worker(args.spec,args.dump)
    if args.stage=='queue':
        from concurrent.futures import ThreadPoolExecutor
        sys.path.insert(0,str(HERE));import back as B
        items=[s.strip() for s in args.spec.split(';') if s.strip()];jobs=[(s,B.spec_jobs(s)[0][0],args.dump,args.maxfail) for s in items]
        with open(DATA/'runq.log','a') as f:f.write(time.strftime('%H:%M:%S',time.gmtime())+f' очередь: {[j[1] for j in jobs]}\n')
        with ThreadPoolExecutor(args.jobs) as pool:list(pool.map(one,jobs))
