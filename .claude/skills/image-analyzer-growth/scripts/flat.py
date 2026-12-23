"""のっぺりした背景に、物が 0〜8 個だけある絵で測る：物の数 × 照明の倍 × 起きた事（同じ・消えた・現れた）

使い方：python flat.py <zreso のあるフォルダ> <seed の始め>（168 組、4 並列で約 80 秒）"""
import sys;sys.path[:0]=[sys.argv[1]]
import cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
from zreso.compare import compare,Rules
from zreso.read import Picture
def one(j):
    n,gain,what,rough,seed=j;cv2.setNumThreads(1);r=np.random.default_rng([seed,n,int(gain*100),rough]);N=300
    noise=lambda:(lambda v:v/v.std()*5)(cv2.GaussianBlur(r.normal(0,1,(N,N)),(0,0),.7))
    y,x=np.mgrid[:N,:N].astype(float);spots=[(60,60),(150,60),(240,60),(60,150),(240,150),(60,240),(150,240),(240,240)];r.shuffle(spots)
    put=lambda v,p,h,s:v+h*np.clip(s+.5-np.hypot(x-p[0]-.3,y-p[1]+.2),0,1)
    H=[float(r.choice([-1,1])*r.uniform(60,200)) for _ in range(n)];Z=[float(r.uniform(4,9)) for _ in range(n)]
    base=np.full((N,N),500.)+rough*8*(x/N-.5)*5
    a=base.copy()
    for k in range(n): a=put(a,spots[k],H[k],Z[k])
    b=base.copy()
    for k in range(n):
        if not(what=='消えた' and k==0): b=put(b,spots[k],H[k],Z[k])
    if what=='現れた': b=put(b,(150,150),120.,5.)
    hot=spots[0] if what=='消えた' else (150,150) if what=='現れた' else None
    A,B=Picture(np.float32(a+noise())),Picture(np.float32((b-500)*gain+500*(gain+1)/2+noise()))
    g=compare(A,B,Rules());c=g['changes']
    near=[q for q in c if hot and np.hypot(q['at'][0]-hot[0],q['at'][1]-hot[1])<12]
    return j,bool(near),len(c)-len(near),g['light'][0]['times']
if __name__=='__main__':
    s0=int(sys.argv[2]);J=[(n,g,w,q,s) for n in (0,1,2,4,8) for g in (1.,.8,1.25) for w in ('同じ','消えた','現れた') for q in (0,1) for s in range(s0,s0+2) if not(n==0 and w=='消えた')]
    T={};G={}
    with ProcessPoolExecutor(4) as ex:
        for (n,g,w,q,s),hit,bad,t in ex.map(one,J,chunksize=4):
            v=T.setdefault((n,w),[0,0,0,0]);v[0]+=1;v[1]+=hit;v[2]+=bad;v[3]+=bad>0
            if n: G.setdefault(n,[]).append(abs(t/g-1))
    for (n,w),v in T.items(): print(f'物 {n} 個　{w}：{v[0]} 組　見つけた {v[1] if w!="同じ" else "―"}　余計 {v[2]} 回（{v[3]} 組）')
    for n,q in G.items(): print(f'物 {n} 個　倍の誤差 中央 {np.median(q):.3f}　10 %以上まちがえた組 {np.mean(np.array(q)>.1):.0%}')
