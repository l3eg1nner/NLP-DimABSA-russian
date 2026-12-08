from lib import *
import gc
S=60; OUT={}
for t in (2,3):
    print('=== ST',t,'| seed 0, 15 голосов, 60 выборок; прирост к ЛУЧШЕЙ/первой модели'); D={}; OUT[t]=[]
    for l,d in CORP:
        C=Corpus(t,l,d,'test',{k:(k,0,'no') for k in 'MGQ'}); rng=np.random.default_rng(5)
        base={k:[C.run(C.pool[k],8)] for k in 'MGQ'}
        r={k:f1(base[k][0]) for k in 'MGQ'}
        out=[f'{l}-{d[:4]} rev={C.nr} gold={int(C.ng.sum())}'," ".join(f'{k}={v:.2f}' for k,v in r.items())]
        for a,b in (('M','G'),('M','Q'),('G','Q')):
            x=mixes(C,a,8,b,7,8,S,rng); y=mixes(C,a,7,b,8,8,S,rng)
            fx,fy=[np.mean([f1(z) for z in q]) for q in (x,y)]
            out.append(f'| {a}+{b}: 8/7 {fx:.2f} 7/8 {fy:.2f}')
            D[l,d,a+b]=((fx+fy)/2-r[a],(fx+fy)/2-r[b])
            if a+b=='MG':
                out.append(f'd(8/7-M)={np.round(boot(base["M"],x),2)} d(7/8-M)={np.round(boot(base["M"],y),2)}')
                z=C.run(np.r_[C.pool['M'],C.pool['G']],16); z15=C.run(np.r_[C.pool['M'],C.pool['G']],15)
                out.append(f'15+15@16 {f1(z):.2f} @15 {f1(z15):.2f} d16-M={np.round(boot(base["M"],[z]),2)}')
                dd=boot(base['M'],[z]); OUT[t].append(dict(corpus=f'{l}-{d}',reviews=C.nr,M=r['M'],G=r['G'],mix16=f1(z),mix15=f1(z15),diff=dd[0],ci_low=dd[1],ci_high=dd[2]))
                best={k:max(f1(C.run(C.pool['M'],h)) for h in range(8,13)) for k in 'M'}
                out.append(f'[диагн. M лучший порог 8..12: {best["M"]:.2f}]')
        print(' '.join(out),flush=True); del C; gc.collect()
    for p in ('MG','MQ','GQ'):
        a=np.array([D[l,d,p] for l,d in CORP]); cl=np.vstack([a[:3].mean(0)[None],a[3:]])
        print(p,'среднее прироста к первой/второй модели по 8 корпусам',a.mean(0).round(2),'по 6 независимым',cl.mean(0).round(2),'SE(6)',(cl.std(0,ddof=1)/6**.5).round(2))
dump('a3',OUT)
