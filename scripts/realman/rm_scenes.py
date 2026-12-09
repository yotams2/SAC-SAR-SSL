import json, csv, sys, collections, os
D=sys.argv[1]
d=json.load(open(os.path.join(D,'dataset_info_scene_info.json'))); d.pop('//comment',None)
rows=[]; tot=[0,0,0]
for k,v in d.items():
    s=v.get('static_duration',[0,0,0]); m=v.get('moving_duration',[0,0,0]); s=s if isinstance(s,list) else [0,0,0]; m=m if isinstance(m,list) else [0,0,0]
    if sum(s)+sum(m)==0: continue
    rows.append((v['scene_type'],k,v['T60'],s,m,(sum(s)+sum(m))/60))
    for i in range(3): tot[i]+=s[i]+m[i]
rows.sort()
for r in rows: print(f"{r[1]:22s} {r[0]:14s} T60 {r[2]:6s} static(min) {r[3]} moving(min) {r[4]} total {r[5]:.2f} h")
print('speech h per split', [round(t/60,1) for t in tot], '; speech scenes', len(rows), dict(collections.Counter(r[0] for r in rows)))
print('static h total', round(sum(sum(r[3]) for r in rows)/60,1), 'moving h', round(sum(sum(r[4]) for r in rows)/60,1))
# speakers per scene (from file paths), static + moving, all splits
inc=collections.defaultdict(lambda: collections.Counter()); n=collections.Counter(); az=[]
csv.field_size_limit(10**9)
for fn in sorted(os.listdir(D)):
    if not fn.endswith('_location.csv'): continue
    for r in csv.DictReader(open(os.path.join(D,fn))):
        p=r['filename'].split('/'); split,scene,mode,spk=p[0],p[2],p[3],p[4]
        dur=(int(r['real_ed'])-int(r['real_st']))/48000
        inc[scene][spk]+=dur/3600; n[(split,mode)]+=1
        if mode=='static': az.append(float(r['angle(°)']))
print('files per (split,mode)', dict(n))
import statistics
print('static azimuth range', min(az), max(az), 'deciles', [round(sorted(az)[int(q*(len(az)-1))]) for q in [i/10 for i in range(11)]])
spk_sc=collections.defaultdict(set)
for sc,c in inc.items():
    for s in c: spk_sc[s].add(sc)
print('speakers', len(spk_sc), '; scenes per speaker pct', sorted(len(v) for v in spk_sc.values()))
for sc in sorted(inc): print(f"  {sc:22s} spk {len(inc[sc]):3d}  h(from csv) {sum(inc[sc].values()):.2f}  {' '.join(sorted(inc[sc]))}")
