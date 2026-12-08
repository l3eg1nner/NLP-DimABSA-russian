from lib import *
import hashlib
for t in (2,3):
    allM=[];allG=[];mx={'8M7G':[],'7M8G':[]}
    for sd in range(5):
        C=Corpus(t,'rus','restaurant','test',{'M':('M',sd,'no'),'G':('G',sd,'no')})
        rng=np.random.default_rng(77+sd)
        if sd==0: print('ST',t,'sent',len(C.ids),'rev',C.nr,'gold',C.ng.sum(),'dupkeys',C.bad,'cands',len(C.cand))
        m=C.run(C.pool['M'],8);g=C.run(C.pool['G'],8)
        om=C.official(*C.vote(C.pool['M'],8)); assert abs(100*om['cF1']-f1(m))<1e-6,(om,f1(m))
        allM.append(m);allG.append(g)
        for (a,b,k) in ((8,7,'8M7G'),(7,8,'7M8G')):
            x=mixes(C,'M',a,'G',b,8,100,rng); mx[k]+=x
            # official on one fixed subset: first a / first b
            s=C.vote(np.r_[C.pool['M'][:a],C.pool['G'][:b]],8); o=C.official(*s); assert abs(100*o['cF1']-f1(C.counts(*s)))<1e-6
            print(sd,k,'first-answers official',round(100*o['cF1'],2),'M',round(f1(m),2),'G',round(f1(g),2),'mean100',round(np.mean([f1(y) for y in x]),2))
    print('M',fmt(mean([summ(x) for x in allM])));print('G',fmt(mean([summ(x) for x in allG])))
    for k in mx: print(k,fmt(mean([summ(x) for x in mx[k]])),'vs M',np.round(boot(allM,mx[k][::5]),2),'vs G',np.round(boot(allG,mx[k][::5]),2))
# дубликаты файлов
h={}
for t in (2,3):
  for m in 'MGQ':
    for sd in range(5):
      for i in range(15):
        for gd in ('no','with'):
          h.setdefault(hashlib.md5(open(anspath(t,'rus','restaurant','test',m,sd,i,gd),'rb').read()).hexdigest(),[]).append((t,m,sd,i,gd))
dup=[v for v in h.values() if len(v)>1]; print('дубли файлов',len(dup),dup[:5])
