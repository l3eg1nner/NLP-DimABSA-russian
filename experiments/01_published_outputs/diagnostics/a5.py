from lib import *
import gc
# 0. независимы ли guided и no-guided ответы
C=Corpus(2,'rus','restaurant','test',{'M':('M',0,'no'),'Mg':('M',0,'with'),'M1':('M',1,'no')})
def sig(j):
    o=[[] for _ in C.ids]
    for c in np.where(C.P[:,j]>0)[0]: o[C.csent[c]].append((c,C.V[c,j],C.A[c,j]))
    return [tuple(sorted(x)) for x in o]
Sg=[sig(j) for j in range(45)]
ag=lambda a,b:np.mean([x==y for x,y in zip(Sg[a],Sg[b])])
print('полное совпадение ответа с VA: no[i]/guided[i]',np.mean([ag(i,15+i) for i in range(15)]).round(3),'no[i]/no[j]',np.mean([ag(i,j) for i in range(15) for j in range(i)]).round(3),'no[i]/guided[j]',np.mean([ag(i,15+j) for i in range(15) for j in range(15) if i!=j]).round(3),'seed0[i]/seed1[i]',np.mean([ag(i,30+i) for i in range(15)]).round(3))
del C,Sg
def errs(C,cols,thr=8):
    sel,v,a=C.vote(cols,thr); c=C.counts(sel,v,a); return c
NB=2000; OUT={'shift':[],'mix_shift_curve':[]}
for t in (2,3):
    for m in 'GQ':
        print('=== ST',t,'модель',m)
        for l,d in CORP:
            dv=Corpus(t,l,d,'dev',{m:(m,0,'no')}); ts=Corpus(t,l,d,'test',{m:(m,0,'no')})
            cd=dv.run(dv.pool[m],8); b=cd[:,4].sum()/cd[:,3].sum(); rng=np.random.default_rng(0)
            w=rng.multinomial(dv.nr,np.ones(dv.nr)/dv.nr,NB); bs=(w@cd[:,4])/np.maximum(w@cd[:,3],1); se=bs.std()
            c0=ts.run(ts.pool[m],8); c1=ts.run(ts.pool[m],8,b); bt=c0[:,4].sum()/c0[:,3].sum()
            msg=f'{l}-{d[:4]} пар dev {int(cd[:,3].sum())} b={b:+.3f} SE={se:.3f} |b|/SE={abs(b)/se:.1f} ошибка A на test={bt:+.3f}  cF1 {f1(c0):.2f}->{f1(c1):.2f} ({f1(c1)-f1(c0):+.2f})'
            OUT['shift'].append(dict(subtask=t,model=m,corpus=f'{l}-{d}',pairs_dev=int(cd[:,3].sum()),b=b,se=se,arousal_error_test=bt,before=f1(c0),after=f1(c1)))
            if l in('rus','ukr','tat'):
                grid=np.arange(-0.2,1.61,0.05); G=np.array([ts.run(ts.pool[m],8,x) for x in grid])  # grid,rev,5
                wt=rng.multinomial(ts.nr,np.ones(ts.nr)/ts.nr,NB)
                num=np.stack([wt@g[:,0] for g in G]); den=wt@(c0[:,1]+c0[:,2]); cf=200*num/den; base=200*(wt@c0[:,0])/den
                idx=np.clip((bs-grid[0])/0.05,0,len(grid)-1.001); lo=idx.astype(int); fr=idx-lo
                g=cf[lo,np.arange(NB)]*(1-fr)+cf[lo+1,np.arange(NB)]*fr-base
                curve=[f1(x)-f1(c0) for x in G]
                msg+=f' | интервал с погрешностью b: [{np.quantile(g,.025):+.2f};{np.quantile(g,.975):+.2f}], P(>0)={np.mean(g>0):.3f}; кривая b=0.2:{np.interp(.2,grid,curve):+.2f} 0.4:{np.interp(.4,grid,curve):+.2f} 0.7:{np.interp(.7,grid,curve):+.2f} 1.0:{np.interp(1.,grid,curve):+.2f} 1.3:{np.interp(1.3,grid,curve):+.2f} 1.6:{np.interp(1.6,grid,curve):+.2f}'
            print(msg,flush=True); del dv,ts; gc.collect()
# общие пары: тот же dev-текст на разных моделях; 15+15@16 + сдвиг
for t,bG in ((2,0.685),(3,0.866)):
    L=[Corpus(t,'rus','restaurant','test',{'M':('M',s,'no'),'G':('G',s,'no')}) for s in range(5)]
    z=[C.run(np.r_[C.pool['M'],C.pool['G']],16) for C in L]; m=[C.run(C.pool['M'],8) for C in L]; g=[C.run(C.pool['G'],8) for C in L]
    gs=[C.run(C.pool['G'],8,bG) for C in L]
    print('ST',t,'M',round(np.mean([f1(x) for x in m]),2),'15+15@16 по 5 сидам',[round(f1(x),2) for x in z],fmt(mean([summ(x) for x in z])),'vs M',np.round(boot(m,z),2),'vs G+shift',np.round(boot(gs,z),2))
    for b in (0.0,0.2,0.4,0.5,0.7,0.9,1.1,1.3): OUT['mix_shift_curve'].append(dict(subtask=t,b=b,mix=np.mean([f1(C.run(np.r_[C.pool['M'],C.pool['G']],16,b)) for C in L]),M=np.mean([f1(C.run(C.pool['M'],8,b)) for C in L]))); print('   диагностика (не подбор): 15+15@16, вычтено',b,round(np.mean([f1(C.run(np.r_[C.pool['M'],C.pool['G']],16,b)) for C in L]),2),' одна M:',round(np.mean([f1(C.run(C.pool['M'],8,b)) for C in L]),2))
    w=np.random.default_rng(0).multinomial(192,np.ones(192)/192,5000); print('   абсолютная 95% погрешность cF1 смеси:',np.quantile(200*(w@z[0][:,0])/(w@(z[0][:,1]+z[0][:,2])),[.025,.975]).round(2))
dump('a5',OUT)
