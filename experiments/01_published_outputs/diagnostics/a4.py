from lib import *
# dev G+Q против test G+Q; концентрация по отзывам
for t in (2,3):
    for l,d in CORP:
        C=Corpus(t,l,d,'dev',{'G':('G',0,'no'),'Q':('Q',0,'no')}); rng=np.random.default_rng(3)
        g=[C.run(C.pool['G'],8)]; q=C.run(C.pool['Q'],8); x=mixes(C,'G',8,'Q',7,8,100,rng)+mixes(C,'G',7,'Q',8,8,100,rng)
        print('dev ST',t,l,d,'rev',C.nr,'sent',len(C.ids),'G',round(f1(g[0]),2),'Q',round(f1(q),2),'mix-G',np.round(boot(g,x[::4]),2))
    C=Corpus(t,'rus','restaurant','test',{'G':('G',0,'no'),'Q':('Q',0,'no'),'M':('M',0,'no')}); rng=np.random.default_rng(3)
    g=[C.run(C.pool['G'],8)]; x=mixes(C,'G',8,'Q',7,8,50,rng)+mixes(C,'G',7,'Q',8,8,50,rng); print('rus test ST',t,'G+Q - G',np.round(boot(g,x),2))
    # SD разности на случайном куске test размером с dev (48 предложений, целыми отзывами)
    A=g[0]; B=np.mean(x,0); rr=np.random.default_rng(0); ds=[]
    ndev=48; per=len(C.ids)/C.nr
    for _ in range(4000):
        i=rr.choice(C.nr,int(round(ndev/per)),False); ds.append(f1(B[i])-f1(A[i]))
    print('  на кусках test ~48 предл.: среднее',np.mean(ds).round(2),'SD',np.std(ds).round(2),'доля < -0.3:',np.mean(np.array(ds)<-0.3).round(2))
    # концентрация M+G
    a=C.run(C.pool['M'],8)
    X=mixes(C,'M',8,'G',7,8,200,rng); Y=mixes(C,'M',7,'G',8,8,200,rng); Z=C.run(np.r_[C.pool['M'],C.pool['G']],16)
    for nm,b in (('8M7G',np.mean(X,0)),('7M8G',np.mean(Y,0)),('15+15@16',Z)):
        F=f1(a)/200
        # вклад отзыва в разность: линеаризация
        T=b[:,1:3].sum(); infl=200*((b[:,0]-a[:,0])-F*(b[:,1]-a[:,1]))/T
        o=np.argsort(-infl); tot=f1(b)-f1(a)
        print('  ',nm,'прирост',round(tot,2),'сумма вкладов',infl.sum().round(2),'отзывов + / - / 0:',(infl>1e-3).sum(),(infl<-1e-3).sum(),(abs(infl)<=1e-3).sum(),'топ-5 вклад',infl[o[:5]].sum().round(2),'топ-10',infl[o[:10]].sum().round(2),'худшие-10',infl[o[-10:]].sum().round(2))
        for k in (5,10,15,20):
            k2=np.ones(C.nr,bool);k2[o[:k]]=False; s=f1(b[k2])-f1(a[k2]); k3=k2.copy();k3[o[-k:]]=False; print('     без',k,'лучших:',round(s,2),' без',k,'лучших и',k,'худших:',round(f1(b[k3])-f1(a[k3]),2),end=';')
        print()
        h=rr.random((2000,C.nr)).argsort(1)[:,:C.nr//2]; hh=np.array([f1(b[i])-f1(a[i]) for i in h]); print('     случайные половины отзывов: доля с приростом>0',(hh>0).mean().round(3))
    print('   8M7G - 7M8G',np.round(boot(Y[:60],X[:60]),2))
    # механика разницы
    vm=C.P[:,C.pool['M']].sum(1);vg=C.P[:,C.pool['G']].sum(1)
    from math import comb
    def pmf(v,k): v=int(v); return np.array([comb(v,j)*comb(15-v,k-j)/comb(15,k) if j<=v and k-j<=15-v else 0 for j in range(k+1)])
    def pp(km,kg):
        r=np.zeros(len(vm))
        for i in range(len(vm)):
            if vm[i]+vg[i]>=8: r[i]=np.convolve(pmf(vm[i],km),pmf(vg[i],kg))[8:].sum()
        return r
    p87,p78=pp(8,7),pp(7,8); dlt=p78-p87
    for nm,mk in (('vg-vm>=8',vg-vm>=8),('vm-vg>=8',vm-vg>=8),('|.|<8',abs(vm-vg)<8)):
        print('   ',nm,'кандидатов',((vm+vg>0)&mk).sum(),'ожид. кортежей 7M8G-8M7G: всего',dlt[mk].sum().round(1),'верных',dlt[mk&C.hit].sum().round(1))
