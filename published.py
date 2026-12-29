"""Vertical round pipes, SI. Reference equations; see originals/README.md for provenance and gaps."""
from math import sqrt,exp,log10,cos,pi
from numba import njit

g=9.81

@njit(cache=True)
def V(L,R,s):return (g*s*(L-R)/L**2)**.25

@njit(cache=True)
def nicklin62(j,D):return 1.2*j+.35*sqrt(g*D)  # turbulent plateau, not a regime map

@njit(cache=True)
def harmathy60(L,R,s):return 1.53*V(L,R,s)  # terminal speed, no C0

@njit(cache=True)
def ishii77(reg,a,L,R,s,D):
    # C0, additive drift. 0=bubbly, 1=slug, 2=churn, 3=annular (turbulent film, eq.96).
    c=1.2-.2*sqrt(R/L);b=sqrt(2.)*V(L,R,s);u=sqrt(g*D*(1-R/L))
    if reg==0:return c,b*(1-a)**1.75
    if reg==1:return c,.35*u
    if reg==2:return c,b
    if reg!=3 or not 0<a<1:raise ValueError('regime or void fraction')
    r=(1-a)/(a+sqrt((1+75*(1-a))*R/(sqrt(a)*L)))
    return 1+r,r*u*sqrt((1-a)/.015)

@njit(cache=True)
def mi84(jg,jl,L,R,s,mu,D):
    # Signed distances: BS [m/s], SC [1], CA by film reversal and entrainment [m/s].
    j=jg+jl;c=1.2-.2*sqrt(R/L);v=V(L,R,s);u=sqrt(g*D*(1-R/L))
    la=sqrt(s/(g*(L-R)));nm=mu/sqrt(L*s*la)
    bs=jg-.3*(c*j+.76*v)
    sc=jg/(c*j+.35*u)-1+.813*(((c-1)*j+.35*u)/(j+.75*u*(u*D*L/mu)**(1/9)))**.75
    ac=jg/(c*j+sqrt(2.)*v)
    rev=jg-sqrt(g*D*(L-R)/R)*(ac-.11)
    ent=jg-v*sqrt(L/R)*nm**(-.2)
    # Do not treat the spurious low-jg root of the reversal criterion as annular.
    reg=0 if bs<=0 else (1 if sc<=0 else (2 if max(rev,ent)<0 else 3))
    return reg,bs,sc,rev,ent

@njit(cache=True)
def hk_bounds(jg,jl,L,R,s,mu,D,coef=1.5,original=False):
    # High-pressure reconstruction (p>10 atm), standard tubing. SI fit to the momentum-flux map.
    v=coef*V(L,R,s);j=jg+jl;ag=jg/(1.2*j+v);rho=(1-ag)*L+ag*R
    bs=jg-.429*jl-.357*v
    disp=j**1.12-4.68*D**.48*sqrt(g*(L-R)/s)*(s/L)**.6*(rho/mu)**.08
    X=L*jl**2
    sc=R*jg**2-(.0051*X**1.7 if X<=74.4 else 25.4*log10(X)-39)
    if original:
        h=.45359237/.3048  # lbm/(ft s^2) to Pa, no gc in the variables
        x=X/h
        sc=R*jg**2-h*(.00673*x**1.7 if x<=50 else 17.1*log10(x)-23.2)
    ann=jg-3.1*V(L,R,s)*sqrt(L/R)
    # fit uses superficial velocities. Not a low pressure or small diameter rule.
    code=3 if ann>=0 else (4 if disp>0 and ag<.52 else (0 if bs<=0 else (2 if sc>0 else 1)))
    return code,bs,sc,ann,disp

@njit(cache=True)
def hk88(reg,L,R,s,D,coef=1.5):
    if reg==0 or reg==4:return 1.2,coef*V(L,R,s)
    if reg not in (1,2):raise ValueError('annular: use hk_film')
    return (1.2 if reg==1 else 1.16),.345*sqrt(g*D*(1-R/L))


def hk_film(jg,jl,L,R,s,mu,mg,D,p,fg):
    # SI, p [Pa abs.], fg: smooth gas Fanning factor provided by caller. Eqs.33-40.
    if min(jg,jl,mu,mg,D,p,fg,s,R,L-R)<=0:raise ValueError('two-phase SI data required')
    U=1e4*jg*mg/s*sqrt(R/L)
    E=min(1.,.0055*U**2.86 if U<4 else .857*log10(U)-.20)
    ac=jg/(jg+E*jl);rc=ac*R+(1-ac)*L
    X=(jl*L/(jg*R))**.9*sqrt(R/L)*(mu/mg)**.1
    a=(1+X**.8)**(-.378);fc=fg*(1+75*(1-a));vg=jg/a
    den=1-rc*vg**2/p
    if den<=0:raise ValueError('acceleration singularity')
    return dict(alpha=a,entrained=E,core_alpha=ac,core_density=rc,film_friction=fc,
                gradient=(g*rc+2*fc*rc*vg**2/D)/den,film_test=jl*L*D/mu>3000)


def hk_gradient(reg,a,j,L,R,D,f,acc):
    # Fanning f, supplied acceleration head acc [Pa/m]. Not the common DynWell friction law.
    rho=(1-a)*L+a*R
    if reg not in (0,1,2,4):raise ValueError('use hk_film')
    return rho*g+2*f*j*j/D*(rho if reg in (0,4) else L*(1-a))+acc

@njit(cache=True)
def average(vb,vt,jg,B):
    w=0. if jg<=B else exp(-.1*B/(jg-B))
    return vb+w*(vt-vb)

@njit(cache=True)
def hks_branch(reg,jg,jl,a,L,R,s,D,swarm=False):
    # Regime is an INPUT. Table 1 SPE 121351 + Lee (52); no invented blending of C0.
    vb=harmathy60(L,R,s);vt=.35*sqrt(g*D*(1-R/L));B=(.30*jl+.25*vb)/.70
    if swarm:vb*=sqrt(1-a)
    if reg==3:return 1.,0.
    if reg not in (0,1,2,4):raise ValueError('regime')
    return (1.2 if reg in (0,1) else 1.15),(vb if reg in (0,4) else average(vb,vt,jg,B))

@njit(cache=True)
def ku_table(d):
    xx=(2.,4.,10.,14.,20.,28.,50.);yy=(0.,1.,2.1,2.5,2.8,3.,3.2)
    if d<=2:return 0.
    for i in range(1,7):
        if d<=xx[i]:return yy[i-1]+(yy[i]-yy[i-1])*(d-xx[i-1])/(xx[i]-xx[i-1])
    return 3.2

@njit(cache=True)
def shi05(a,j,L,R,s,D,optimized=False,pan_ku=False,cosine=False,fv=1.):
    # Published water/gas fit or original default. Last three arguments expose controls.
    d=D*sqrt(g*(L-R)/s);v=V(L,R,s)
    K=sqrt(142/d*(sqrt(1+d*d/(142**2*.008))-1)) if pan_ku else ku_table(d)
    if K==0:raise ValueError('Ku=0: flooding scale undefined')
    if optimized:c,x1,x2,m=1.,.06,.21,1.85
    else:
        b=max(a,fv*a*abs(j)/(K*v*sqrt(L/R)));y=min(1.,max(0.,(b-.3)/.7))
        c,x1,x2,m=1.2/(1+.2*y*y),.2,.4,1.
    t=min(1.,max(0.,(a-x1)/(x2-x1)))
    if cosine:t=.5*(1-cos(pi*t))
    return c,m*(1-a*c)*((1-t)*1.53+t*c*K)*v/(a*c*sqrt(R/L)+1-a*c)

@njit(cache=True)
def bg14(a,j,beta,L,R,s,mu,D,eps=.0001):
    # Upward circular case only. Solve Colebrook for 1/sqrt(Fanning); no Reynolds floor.
    re=L*j*D/mu
    if re<=0 or beta<0 or beta>1 or eps<0 or eps>=D:raise ValueError('Re, beta, roughness')
    lo,hi=0.,40.
    for _ in range(58):
        y=.5*(lo+hi)
        if y+4*log10(eps/(3.7*D)+1.256*y/re)>0:hi=y
        else:lo=y
    if abs(y+4*log10(eps/(3.7*D)+1.256*y/re))>1e-9:raise ArithmeticError('Fanning')
    x=R*beta/(L*(1-beta)+R*beta)
    t=.2*(1-sqrt(R/L))*((2.6-beta)**.15-1/y)*(1-x)**1.5
    c=(2-(R/L)**2)/(1+(re/1000)**2)+(1+t)/(1+(1000/re)**2)
    c2=1. if mu<=.01 else (.434/log10(mu/.001))**.15
    c3=min(1.,(sqrt(s/(g*(L-R)))/D/.025)**.9)
    return c,.35*sqrt(g*D*(1-R/L))*sqrt(1-a)*c2*c3

@njit(cache=True)
def film_holdup(jg,jl,L,R,mu,mg):
    if min(jg,jl,mu,mg)<=0:raise ValueError('film requires both upward phases')
    X=(jl*L/(jg*R))**.9*sqrt(R/L)*(mu/mg)**.1
    return (1+X**.8)**(-.378)
