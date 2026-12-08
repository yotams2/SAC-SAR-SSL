import json, os, sys, collections
D=sys.argv[1]
H=collections.defaultdict(float)  # (scene, spk, tag, len>=4) -> h
spk_sc=collections.defaultdict(set)
for fn in os.listdir(os.path.join(D,'meta')):
    for s in json.load(open(os.path.join(D,'meta',fn))):
        d=s['stop']-s['start']; t='S' if s['spatial_prompt'].strip('"').upper().startswith('[STATIC') else 'D'
        H[(s['scene'],s['speaker_name'],t,d>=4)]+=d/3600; spk_sc[s['speaker_name']].add(s['scene'])
def h(f): return round(sum(v for k,v in H.items() if f(*k)),1)
for sc in (5,6,7):
    print(f"scene {sc}: all {h(lambda a,b,c,d:a==sc)} h; STATIC {h(lambda a,b,c,d:a==sc and c=='S')} h; STATIC>=4s {h(lambda a,b,c,d:a==sc and c=='S' and d)} h")
for test in (5,6,7):
    only={sp for sp,s in spk_sc.items() if s=={test}}
    shared={sp for sp,s in spk_sc.items() if test in s and len(s)>1}
    print(f"\nHOLD OUT room {test}: test speakers (only in room {test}) = {len(only)}; test h {h(lambda a,b,c,d:a==test and b in only)} (STATIC>=4s {h(lambda a,b,c,d:a==test and b in only and c=='S' and d)})")
    print(f"   train = other rooms minus nothing: {h(lambda a,b,c,d:a!=test)} h (STATIC>=4s {h(lambda a,b,c,d:a!=test and c=='S' and d)}); discarded (room-{test} speakers also elsewhere): {h(lambda a,b,c,d:a==test and b in shared)} h; dev candidates: hold out speakers inside train rooms")
