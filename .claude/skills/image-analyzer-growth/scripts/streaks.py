"""壁や橋のような面：目地と板のある、ざらついた面に、ひび・ずれ・傾き・目地が消えた・変化なし。名前まで合っているかを数える
使い方：python streaks.py <zreso のあるフォルダ> <seed の始め> <組数> <並列>"""
import sys;sys.path[:0]=[sys.argv[1]]
import cv2,numpy as np,time
from concurrent.futures import ProcessPoolExecutor
from zreso.compare import compare,Rules
from zreso.read import Picture
H,W=260,340;KIND=('ひび','ずれ','傾き','目地が消えた','変化なし')
def scene(seed,what):
    r=np.random.default_rng(seed);big=4;h,w=H*big,W*big
    tex=sum(k*cv2.resize(cv2.GaussianBlur(r.normal(0,1,(H*2,W*2)).astype(np.float32),(0,0),s)*s*3.5,(w,h),interpolation=cv2.INTER_CUBIC) for s,k in((1.,2.5),(4.,3.),(20.,5.)))
    wall=150+tex;x1,y1=r.integers(90,150)*big,r.integers(70,120)*big
    def draw(ev):
        v=wall.copy();cv2.line(v,(0,y1),(w,y1),95,3*big);
        if ev!='目地が消えた': cv2.line(v,(x1,0),(x1,y1),95,3*big)
        c=((x1/big+70)*big,(y1/big+75)*big);dx=dy=t=0.
        if ev=='ずれ': a=r.uniform(0,6.28);k=r.uniform(1.5,4)*big;dx,dy=k*np.cos(a),k*np.sin(a)
        if ev=='傾き': t=r.choice([-1,1])*r.uniform(3,8)
        cv2.fillConvexPoly(v,np.int32(cv2.boxPoints(((c[0]+dx,c[1]+dy),(70*big,34*big),t))),205)
        hot=None
        if ev=='ひび':
            wd=r.uniform(.8,2.2);p=np.float64([r.uniform(30,W-90),r.uniform(20,H-60)])*big;a=r.uniform(0,6.28);P=[p]
            if abs(p[1]/big+30-H/2)>0 and np.cos(a)*(W/2-p[0]/big)<0: a+=np.pi
            for _ in range(int(r.integers(9,18))): a+=r.normal(0,.35);P.append(P[-1]+5*big*np.float64([np.cos(a),np.sin(a)]))
            m=np.zeros((h,w),np.uint8);cv2.polylines(m,[np.int32(P)],False,1,max(1,int(wd*big)));v=np.where(m>0,v-r.uniform(35,80),v);hot=cv2.resize(m,(W,H),interpolation=cv2.INTER_AREA)>0
        return v,hot
    noise=lambda v:Picture(np.float32(np.clip(cv2.resize(cv2.GaussianBlur(np.float32(v),(0,0),.7*big),(W,H),interpolation=cv2.INTER_AREA)+r.normal(0,2,(H,W)),0,255)))
    a,_=draw('');b,hot=draw(what);M=np.float32([[1,0,r.uniform(-3,3)*big],[0,1,r.uniform(-3,3)*big]]);g=r.uniform(.93,1.07)
    b=cv2.warpAffine(np.float32(b),M,(w,h),borderMode=cv2.BORDER_REPLICATE)*g
    if hot is None: hot=np.abs(cv2.resize(np.float32(draw('')[0]-draw(what)[0]),(W,H)))>25 if what in('目地が消えた',) else np.zeros((H,W),bool)
    if what in('ずれ','傾き'): cv2.rectangle(q:=np.zeros((H,W),np.uint8),(int(x1/big+25),int(y1/big+48)),(int(x1/big+115),int(y1/big+102)),1,-1);hot=q>0
    return noise(a),noise(b),cv2.dilate(np.uint8(hot),np.ones((13,13)))>0
def one(j):
    cv2.setNumThreads(1);s,k=j;a,b,hot=scene([s,k],KIND[k]);t=time.time();g=compare(a,b,Rules());m=g['_']['marks']
    say=lambda c:(c.get('trait') or {}).get('what') or c['kind']
    return KIND[k],[(say(c),bool((hot&(m==c['no'])).any()),c['px'],(c.get('trait') or {}).get('on_border')) for c in g['changes']],time.time()-t
if __name__=='__main__':
    s0,n=int(sys.argv[2]),int(sys.argv[3]);T={}
    with ProcessPoolExecutor(int(sys.argv[4])) as ex:
        for k,rows,t in ex.map(one,[(s,k) for s in range(s0,s0+n) for k in range(5)]): T.setdefault(k,[]).append((rows,t))
    from collections import Counter
    for k,L in T.items(): print(k,'見つけた',sum(any(q[1] for q in r) for r,_ in L),'/',len(L),'　傷の所の名前（一番広い物）',dict(Counter(max((q for q in r if q[1]),key=lambda q:q[2])[0] for r,_ in L if any(q[1] for q in r))),'　全部',dict(Counter(q[0] for r,_ in L for q in r if q[1])),'　余計',dict(Counter(q[0] for r,_ in L for q in r if not q[1])),round(np.mean([t for _,t in L]),1),'秒')
