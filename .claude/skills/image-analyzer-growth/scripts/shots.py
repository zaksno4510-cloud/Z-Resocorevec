"""続けて撮った写真を重ねる --more の台。先に素材を全部作り、後で測る。4 倍の細かさで描いて写す。1 組＝手本 1 枚＋撮り直し 4 枚。奇数の組は、3 枚目だけに物が横切る。

    python shots.py make <素材フォルダ> --seed 1 [--many 16]
    python shots.py run  <素材フォルダ> [-o 結果.json]          一枚だけの時と、四枚を重ねた時（zreso.shots.pile）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
cv2.setNumThreads(1)
warnings.simplefilter("ignore")

K,N,SIG=4,320,4.
def scene(r):
    H=N*K;y,x=np.mgrid[:H,:H].astype(np.float32)/K
    v=110+18*np.sin(x/47+r.random()*6)*np.cos(y/39)
    for _ in range(14):
        a,b=r.integers(0,H-80,2);w,h=r.integers(60,320,2);v[b:b+h,a:a+w]=float(r.integers(60,190))
    for _ in range(26):
        p,q=(tuple(int(t) for t in r.integers(0,H,2)) for _ in range(2));cv2.line(v,p,q,float(r.integers(40,210)),int(r.integers(2,14)),cv2.LINE_AA)
    a,b=r.integers(100,H-500,2);s=np.sin(2*np.pi*np.arange(400)/K/2.8);v[b:b+300,a:a+400]=125+45*s      # 細かい縞（周期2.8px）
    return v
def shoot(big,r,move,turn,sig):
    H=N*K;c=(H-1)/2;t=np.deg2rad(turn);R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    v=cv2.GaussianBlur(big,(0,0),.5*K)
    if turn or any(move):
        off=np.array([c,c])-R@np.array([c+move[1]*K,c+move[0]*K]);v=ndimage.affine_transform(v,R,off,order=3,mode='nearest')
    v=cv2.resize(v,(N,N),interpolation=cv2.INTER_AREA)
    return np.uint8(np.clip(np.rint(v+r.normal(0,sig,v.shape)),0,255))
def make(out,seed,many):
    out.mkdir(parents=True,exist_ok=True)
    for k in range(many):
        r=np.random.default_rng([seed,k]);v=scene(r);w=v.copy();truth=[]
        if k%4!=3:
            for _ in range(900):
                if len(truth)==5:break
                a,b=r.uniform(24,N-24,2);kind='点' if r.random()<.6 else '筋';size=float(r.uniform(2.5,8) if kind=='点' else r.uniform(10,26))
                if any(np.hypot(a-t['at'][0],b-t['at'][1])<45 for t in truth):continue
                m=np.zeros_like(v);cn=float(np.exp(r.uniform(np.log(1.2),np.log(8))))
                if kind=='点':cv2.circle(m,(int(a*K),int(b*K)),int(size/2*K),1.,-1,cv2.LINE_AA)
                else:
                    t=r.uniform(0,np.pi);d=size/2*np.array([np.cos(t),np.sin(t)]);cv2.line(m,(int((a-d[0])*K),int((b-d[1])*K)),(int((a+d[0])*K),int((b+d[1])*K)),1.,int(1.4*K),cv2.LINE_AA)
                w+=m*cn*SIG*(1 if r.random()<.5 else -1);truth.append(dict(at=[a,b],size=size,kind=kind,cnr=cn))
        cv2.imwrite(str(out/f'{k:02d}_ref.png'),shoot(v,r,(0,0),0,SIG/3))
        intr=None
        for j in range(4):
            u=w
            if k%2 and j==2:                                              # 3枚目だけに、物が横切る
                for _ in range(500):
                    a,b=r.uniform(40,N-40,2)
                    if all(np.hypot(a-t['at'][0],b-t['at'][1])>40 for t in truth):break
                u=w.copy();cv2.ellipse(u,(int(a*K),int(b*K)),(11*K,7*K),float(r.uniform(0,180)),0,360,float(r.choice([20,235])),-1,cv2.LINE_AA);intr=[a,b]
            mv=(0,0) if j==0 else tuple(r.uniform(-2.5,2.5,2));tn=0 if j==0 or k%3 else float(r.uniform(-.4,.4))
            cv2.imwrite(str(out/f'{k:02d}_shot{j}.png'),shoot(u,r,mv,tn,SIG))
        clean=shoot(w,r,(0,0),0,0);cv2.imwrite(str(out/f'{k:02d}_clean.png'),clean)
        (out/f'{k:02d}.json').write_text(json.dumps(dict(truth=truth,intruder=intr)))


def merged(how,shots):
    from zreso.shots import pile
    return shots[0] if how=='一枚' else pile(shots)
def one(a):
    d,k,how=a
    from zreso.compare import compare
    from zreso.read import read
    from zreso import fields
    t=json.loads((d/f'{k}.json').read_text());shots=[read(str(d/f'{k}_shot{j}.png')) for j in range(4)];t0=time.time()
    p=merged(how,shots);t1=time.time();clean=np.float32(cv2.imread(str(d/f'{k}_clean.png'),0));v=p.stored if p.stored.ndim==2 else p.stored[...,0];e=(np.float32(v)-clean)[12:-12,12:-12]
    if t['intruder']:
        y,x=np.mgrid[12:308,12:308];far=np.hypot(x-t['intruder'][0],y-t['intruder'][1])>22;ghost=float(np.abs(e[~far]).max());e=e[far]
    else:ghost=0.
    g=compare(read(str(d/f'{k}_ref.png')),p,fields.rules('general'));ok=g['verdict']!='比べられない'
    def tell(rows):
        got=set();extra=0;gh=0
        for c in rows:
            x,y,w,h=c['box'];m=4;hit=[i for i,q in enumerate(t['truth']) if x-m<=q['at'][0]<=x+w+m and y-m<=q['at'][1]<=y+h+m and w*h<=25*max(q['size'],4)**2]
            if hit:got|=set(hit)
            elif t['intruder'] and np.hypot(x+w/2-t['intruder'][0],y+h/2-t['intruder'][1])<20:gh+=1
            else:extra+=1
        return sorted(got),extra,gh
    return dict(k=k,how=how,ok=ok,sure=tell(g['changes']) if ok else None,all=tell(g['changes']+g['maybe']) if ok else None,rest=float(np.sqrt((e**2).mean())),ghost=ghost,sec=t1-t0,cnr=[q['cnr'] for q in t['truth']])

def main():
    a=argparse.ArgumentParser();a.add_argument('what',choices=('make','run'));a.add_argument('folder',type=Path);a.add_argument('--seed',type=int,default=1);a.add_argument('--many',type=int,default=16);a.add_argument('-o');a=a.parse_args()
    if a.what=='make':return make(a.folder,a.seed,a.many)
    ks,hows=sorted(p.stem for p in a.folder.glob('??.json')),('一枚','重ねる')
    with ProcessPoolExecutor(4) as ex:R=list(ex.map(one,[(a.folder,k,h) for h in hows for k in ks]))
    if a.o:Path(a.o).write_text(json.dumps(R,ensure_ascii=False))
    for h in hows:
        r=[q for q in R if q['how']==h and q['ok']];n=sum(len(q['cnr']) for q in r);low=lambda key:sum(1 for q in r for i in q[key][0] if q['cnr'][i]<3);nl=sum(c<3 for q in r for c in q['cnr'])
        print(f"{h}\t確か {sum(len(q['sure'][0]) for q in r)}/{n}（弱 {low('sure')}/{nl}）候補まで {sum(len(q['all'][0]) for q in r)}（弱 {low('all')}）余計 {sum(q['sure'][1] for q in r)}({sum(q['all'][1] for q in r)}) 横切り {sum(q['sure'][2] for q in r)}({sum(q['all'][2] for q in r)}) 残り {np.mean([q['rest'] for q in r]):.3f} 影 {np.mean([q['ghost'] for q in r if q['ghost']]):.1f} 重ね {np.mean([q['sec'] for q in r]):.1f}s 比べられない {sum(not q['ok'] for q in R if q['how']==h)}",flush=True)


if __name__=='__main__':
    main()
