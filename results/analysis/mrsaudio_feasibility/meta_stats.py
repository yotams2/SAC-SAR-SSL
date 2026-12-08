import json, os, sys, collections, statistics as st
D=sys.argv[1]; out=sys.argv[2]
scene_h=collections.Counter(); scene_sess=collections.defaultdict(set); scene_spk=collections.defaultdict(set)
spk_scene_h=collections.defaultdict(collections.Counter); ear=collections.defaultdict(collections.Counter); cam=collections.Counter()
durs=[]; tags=collections.Counter(); tagdur=collections.Counter(); sess_rows=[]; keys=collections.Counter(); multi_scene=0; ear_var_sess=0
for fn in sorted(os.listdir(D)):
    d=json.load(open(os.path.join(D,fn))); s=fn[:-5]
    scenes=set(); ears=set(); spk=set(); tot=0
    for seg in d:
        for k in seg: keys[k]+=1
        dur=seg['stop']-seg['start']; durs.append(dur); tot+=dur
        sc=seg.get('scene'); scenes.add(sc); e=tuple(seg.get('ear_pos') or []); ears.add(e); ear[sc][e]+=1; cam[tuple(seg.get('camera_pos') or [])]+=1
        sp=seg.get('speaker_name'); spk.add(sp); scene_h[sc]+=dur/3600; scene_spk[sc].add(sp); scene_sess[sc].add(s); spk_scene_h[sp][sc]+=dur/3600
        p=seg.get('spatial_prompt','').strip('"').upper()
        t='STATIC' if p.startswith('[STATIC') else 'DYNAMIC' if p.startswith('[DYNAMIC') else 'OTHER'
        tags[t]+=1; tagdur[t]+=dur
    multi_scene+=len(scenes)>1; ear_var_sess+=len(ears)>1
    sess_rows.append((s,sorted(map(str,scenes)),len(ears),len(spk),round(tot/3600,3),len(d)))
durs.sort(); q=lambda p: round(durs[int(p*(len(durs)-1))],2)
L=[]; P=L.append
P(f"keys: {dict(keys)}")
P(f"segments {len(durs)}  total h {sum(durs)/3600:.1f}  seg dur pct 5/25/50/75/95/99: {[q(x) for x in (.05,.25,.5,.75,.95,.99)]}  max {durs[-1]:.1f}")
P(f"frac segs >=4s {sum(d>=4 for d in durs)/len(durs):.3f} (hours {sum(d for d in durs if d>=4)/3600:.1f}); >=10s {sum(d>=10 for d in durs)/len(durs):.3f} (hours {sum(d for d in durs if d>=10)/3600:.1f})")
P(f"tags count {dict(tags)}  hours {{ {', '.join(f'{k}: {v/3600:.1f}' for k,v in tagdur.items())} }}")
P(f"sessions {len(sess_rows)}; with >1 scene {multi_scene}; with >1 ear_pos {ear_var_sess}")
P(f"speakers {len(spk_scene_h)}; scenes {len(scene_h)}")
for sc in sorted(scene_h, key=str):
    P(f"scene {sc}: {scene_h[sc]:.1f} h, {len(scene_sess[sc])} sessions, {len(scene_spk[sc])} speakers; ear_pos variants {len(ear[sc])}: {ear[sc].most_common(4)}")
P(f"camera_pos variants: {cam.most_common(8)}")
P("speaker -> hours per scene:")
for sp in sorted(spk_scene_h, key=str):
    P(f"  {sp}: " + ", ".join(f"{sc}:{h:.1f}" for sc,h in sorted(spk_scene_h[sp].items(), key=lambda x:str(x[0]))))
open(out,'w').write('\n'.join(L)+'\n\nsessions (name, scenes, n_ear, n_spk, h, n_seg)\n'+'\n'.join(map(str,sess_rows)))
print('\n'.join(L))
