"""Шаг 4, разбор падений SuperLU: свойства сохранённой матрицы (stat) и попытка разложения (lu).
Запуск: python step4_backflow/diag/crashmat.py step4_backflow/diag/crash_choke14_q22_400_1.npz stat"""
import sys,numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
z=np.load(sys.argv[1]);n=len(z['indptr'])-1;A=csc_matrix((z['data'],z['indices'],z['indptr']),shape=(n,n))
if sys.argv[2]=='stat':
    D=A.toarray();ad=abs(D);col=ad.max(axis=0);row=ad.max(axis=1);s=np.linalg.svd(D,compute_uv=False)
    print('n',n,'nnz',A.nnz,'конечны',bool(np.isfinite(A.data).all()),'max|a|',f'{ad.max():.3g}','нулевых строк',int((row==0).sum()),'нулевых столбцов',int((col==0).sum()),
          'мин. строка',f'{row.min():.3g}','(номер',int(row.argmin()),') мин. столбец',f'{col.min():.3g}','(номер',int(col.argmin()),') сингулярные числа max/min',f'{s[0]:.3g}',f'{s[-1]:.3g}',flush=True)
    r=np.argsort(row)[:4];print('самые малые строки:',[(int(i),int(i)%4,int(i)//4,f'{row[i]:.2g}') for i in r]);big=np.argwhere(ad>1e-3*ad.max());print('крупные элементы (строка, столбец):',[(int(a),int(b)) for a,b in big[:8]])
else:
    try:lu=splu(A);x=lu.solve(np.ones(n));print('splu прошёл, решение конечно:',bool(np.isfinite(x).all()),flush=True)
    except Exception as e:print('исключение',repr(e),flush=True)
