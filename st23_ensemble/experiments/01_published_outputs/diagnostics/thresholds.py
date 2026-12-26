from lib import *
OUT={}
for t in (2,3):
    print('=== ST',t); o=OUT[t]={'seeds':[0,1,2],'single':{},'votes30':{}}
    Cs=[Corpus(t,'rus','restaurant','test',{'M':('M',sd,'no'),'G':('G',sd,'no'),'Q':('Q',sd,'no'),'Mg':('M',sd,'with'),'Gg':('G',sd,'with')}) for sd in (0,1,2)]
    def single(p,thr): return [C.run(C.pool[p],thr) for C in Cs]
    for p in 'MGQ':
        for thr in (5,6,7,8,9,10,11,12,13,14,15): o['single'][f'{p}@{thr}']=s=mean([summ(x) for x in single(p,thr)]); print(p,thr,fmt(s))
    for p in 'MG':
        rng=np.random.default_rng(1)
        for k,th in ((8,8),(7,7),(5,3),(7,4),(9,5),(11,6),(13,7)):
            print(p,'выборка',k,'порог',th,fmt(mean([summ(C.run(rng.choice(C.pool[p],k,False),th)) for C in Cs for _ in range(60)])))
    print('--- 30 голосов')
    Z={}
    for n,(a,b) in {'15M+15G':('M','G'),'15M+15M(guided)':('M','Mg'),'15G+15G(guided)':('G','Gg'),'15M+15Q':('M','Q'),'15G+15Q':('G','Q')}.items():
        for th in (15,16):
            Z[n,th]=[C.run(np.r_[C.pool[a],C.pool[b]],th) for C in Cs]; o['votes30'][f'{n}@{th}']=s=mean([summ(x) for x in Z[n,th]]); print(n,th,fmt(s))
    print('Mg',fmt(mean([summ(x) for x in single('Mg',8)])))
    b=single('M',8)
    for n in (('15M+15G',15),('15M+15G',16),('15M+15M(guided)',16)): print(n,'vs M8/15',np.round(boot(b,Z[n]),2))
    print('15M+15G vs 15M+15Mg (16)',np.round(boot(Z['15M+15M(guided)',16],Z['15M+15G',16]),2))
    for th in (9,10,11,12): print('15M+15G@16 vs M@',th,np.round(boot(single('M',th),Z['15M+15G',16]),2))
    # ячейки по голосам
    C=Cs[0]; vm=C.P[:,C.pool['M']].sum(1).astype(int); vg=C.P[:,C.pool['G']].sum(1).astype(int)
    bins=[(0,0),(1,3),(4,7),(8,11),(12,14),(15,15)]
    print('строки M, столбцы G: кортежей / доля верных %')
    for lo,hi in bins:
        print((lo,hi),' | '.join(f"{((vm>=lo)&(vm<=hi)&(vg>=l2)&(vg<=h2)).sum():4d}/{100*C.hit[(vm>=lo)&(vm<=hi)&(vg>=l2)&(vg<=h2)].mean() if ((vm>=lo)&(vm<=hi)&(vg>=l2)&(vg<=h2)).any() else 0:3.0f}" for l2,h2 in bins))
    m=vm>=8; x=(vm+vg)>=16
    print('удалено M>=8 но не 16/30:',(m&~x).sum(),'верных',C.hit[m&~x].sum(),' добавлено:',(x&~m).sum(),'верных',C.hit[x&~m].sum(), 'общих',(x&m).sum(),C.hit[x&m].sum())
    # уверенные только Mistral: сколько проходит в 8M+7G
    print('M=15 & G=0:',((vm==15)&(vg==0)).sum(),C.hit[(vm==15)&(vg==0)].sum(),'G=15&M=0',((vg==15)&(vm==0)).sum(),C.hit[(vg==15)&(vm==0)].sum())
dump('a2',OUT)
