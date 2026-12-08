import json, sys, urllib.request, re
repo, path, out = sys.argv[1:4]
url=f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}?recursive=true&limit=1000"
allf=[]
while url:
    r=urllib.request.urlopen(url, timeout=120); allf+=json.load(r)
    m=re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get('Link','') or ''); url=m.group(1) if m else None
json.dump(allf, open(out,'w'))
print(len(allf))
