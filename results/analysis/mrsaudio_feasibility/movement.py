import sys, os, json, math, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npyread import load
D=sys.argv[1]
meta={}
for s in open(os.path.join(D,'traj_sessions.txt')).read().split():
    for seg in json.load(open(os.path.join(D,'meta',s+'.json'))):
        meta[(s,seg['item_name'])]=seg
def az(p): return math.degrees(math.atan2(p[1],p[0]))
def el(p): return math.degrees(math.atan2(p[2],math.hypot(p[0],p[1])))
def wrap(a): return (a+180)%360-180
res=collections.defaultdict(list); pos=collections.defaultdict(list); dt=collections.Counter(); tags=collections.Counter(); cover=[]
for fn in sorted(os.listdir(os.path.join(D,'traj'))):
    s,item=fn[:-4].split('_',1); m=meta[(s,item)]; sc=m['scene']
    t='STATIC' if m['spatial_prompt'].strip('"').upper().startswith('[STATIC') else 'DYNAMIC'
    h,v=load(os.path.join(D,'traj',fn)); c=h['shape'][1]
    rows=[v[i*c:(i+1)*c] for i in range(len(v)//c)]
    if not rows: continue
    tags[len(set(r[4] for r in rows))]+=1
    for a,b in zip(rows,rows[1:]): dt[round(b[3]-a[3])]+=1
    dur=m['stop']-m['start']; cover.append((rows[-1][3]-rows[0][3])/1000/max(dur,1e-3))
    for r in rows[::10]: pos[sc].append(r[:3])
    for W in (4.0,10.0):
        if dur<W: continue
        t0=rows[0][3]
        while t0+W*1000<=rows[-1][3]+1:
            w=[r for r in rows if t0<=r[3]<t0+W*1000]
            if len(w)>=2:
                a0=az(w[0]); d=[wrap(az(r)-a0) for r in w]
                rng=max(d)-min(d)
                e=[el(r) for r in w]; dist=[math.hypot(*r[:3]) for r in w]
                tr=sum(math.dist(a[:3],b[:3]) for a,b in zip(w,w[1:]))
                for key in (('ALL',W),(t,W),(f'scene{sc}',W)):
                    res[key].append((rng,max(e)-min(e),max(dist)-min(dist),tr,abs(wrap(az(w[-1])-a0))))
            t0+=W*1000
def pct(x,ps=(.5,.75,.9,.95)):
    x=sorted(x); return [round(x[int(p*(len(x)-1))],1) for p in ps]
print('trajectory dt (ms) counts',dt.most_common(5)); print('tags per segment',dict(tags)); print('traj span / segment dur pct',pct(cover,(.05,.5,.95)))
for sc,P in sorted(pos.items()):
    for i,n in enumerate('xyz'): print(f'scene {sc} {n} pct5/50/95',pct([p[i] for p in P],(.05,.5,.95)))
    print(f'scene {sc} dist',pct([math.hypot(*p) for p in P],(.05,.5,.95)),' el',pct([el(p) for p in P],(.05,.5,.95)))
print('\nwindow   n   az-range p50/75/90/95 (deg) | el-range | dist-range (m) | path length (m) | |az end-start|')
for k in sorted(res,key=str):
    r=res[k]; print(k,len(r),'|',pct([x[0] for x in r]),'|',pct([x[1] for x in r]),'|',pct([x[2] for x in r]),'|',pct([x[3] for x in r]),'|',pct([x[4] for x in r]))
    print('    frac az-range <5/10/20 deg:',[round(sum(x[0]<th for x in r)/len(r),3) for th in (5,10,20)])
