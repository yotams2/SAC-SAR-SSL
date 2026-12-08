import sys, os, json, math, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npyread import load
D=sys.argv[1]; random.seed(7); out=[]
meta={}
for s in open(os.path.join(D,'traj_sessions.txt')).read().split():
    for seg in json.load(open(os.path.join(D,'meta',s+'.json'))): meta[(s,seg['item_name'])]=seg
cand={5:[],6:[],7:[]}
for fn in sorted(os.listdir(os.path.join(D,'traj'))):
    s,item=fn[:-4].split('_',1); m=meta[(s,item)]
    if not m['spatial_prompt'].strip('"').upper().startswith('[STATIC') or not (4<=m['stop']-m['start']<=8): continue
    h,v=load(os.path.join(D,'traj',fn)); c=h['shape'][1]; rows=[v[i*c:(i+1)*c] for i in range(len(v)//c)]
    mx=[sum(r[i] for r in rows)/len(rows) for i in range(3)]
    if max(math.dist(r[:3],mx) for r in rows)>0.1: continue
    az=math.degrees(math.atan2(mx[1],mx[0]))
    cand[m['scene']].append((az,m['wav_fn'],[round(x,2) for x in mx],m['spatial_prompt'][:60]))
for sc,L in cand.items():
    L.sort(); bins={}
    for x in L: bins.setdefault(int((x[0]+180)//45),x)
    out+=list(bins.values())
for o in out: print(json.dumps(o,ensure_ascii=False))
