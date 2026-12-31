"""Очередь опытов шага 5: каждый расчёт отдельным процессом, после сбоя продолжает с сохранённого состояния.
    python step5_choke_ramp/queue5.py --jobs 4 имя1 имя2 ...   (без имён: все опыты из exps.py)"""
import sys,subprocess,time,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('names',nargs='*');ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--tries',type=int,default=8);a=ap.parse_args()
sys.path.insert(0,str(HERE));import exps
todo=[n for n in (a.names or list(exps.EXPS)) if not (HERE/'data'/f'prof_{n}.npz').exists()];run={};tries={n:0 for n in todo};log=open(HERE/'data'/'queue5.log','a')
while todo or run:
    while todo and len(run)<a.jobs:
        n=todo.pop(0);tries[n]+=1;run[n]=subprocess.Popen([sys.executable,str(HERE/'ramp.py'),'one','--spec',n],stdout=log,stderr=subprocess.STDOUT)
        print(time.strftime('%H:%M:%S'),'start',n,'try',tries[n],file=log,flush=True)
    time.sleep(5)
    for n,p in list(run.items()):
        rc=p.poll()
        if rc is None:continue
        del run[n];print(time.strftime('%H:%M:%S'),'end',n,'rc',rc,file=log,flush=True)
        if rc!=0 and tries[n]<a.tries:todo.append(n)
