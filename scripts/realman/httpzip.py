import io, sys, urllib.request, zipfile, collections
class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url=url; r=urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60)
        self.size=int(r.headers['Content-Length']); self.pos=0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, wh=0):
        self.pos = off if wh==0 else self.pos+off if wh==1 else self.size+off; return self.pos
    def read(self, n=-1):
        if n<0: n=self.size-self.pos
        if n==0: return b''
        req=urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos+n-1}'})
        d=urllib.request.urlopen(req, timeout=120).read(); self.pos+=len(d); return d
    def readinto(self, b):
        d=self.read(len(b)); b[:len(d)]=d; return len(d)
for name in sys.argv[1:]:
    url=f'https://zenodo.org/records/3630471/files/{name}?download=1'
    z=zipfile.ZipFile(io.BufferedReader(HttpFile(url), 1<<20))
    infos=z.infolist(); print(name, len(infos), 'entries', round(sum(i.file_size for i in infos)/1e9,2),'GB uncompressed')
    arr=collections.Counter(); sz=collections.Counter(); tasks=collections.defaultdict(set)
    for i in infos:
        p=i.filename.split('/')
        if i.filename.endswith('.wav') and 'audio_array_' in i.filename:
            a=p[-2]; arr[a]+=1; sz[a]+=i.file_size; tasks[a].add(next((x for x in p if x.startswith('task')),'?'))
    for a in sorted(arr): print(f'  {a:12s} recordings {arr[a]:3d}  {sz[a]/1e9:6.2f} GB  tasks {sorted(tasks[a])}')
    print('  sample paths:', [i.filename for i in infos if 'dummy' in i.filename][:8])

def peek(name, members, nbytes=1500):
    url=f'https://zenodo.org/records/3630471/files/{name}?download=1'
    z=zipfile.ZipFile(io.BufferedReader(HttpFile(url), 1<<20))
    top=sorted({i.filename.split('/')[0]+'/'+(i.filename.split('/')[1] if '/' in i.filename else '') for i in z.infolist()})
    print('top-level:', top[:20])
    print('non-recording files:', [i.filename for i in z.infolist() if 'recording' not in i.filename][:30])
    for m in members:
        print('==', m); print(z.read(m)[:nbytes].decode(errors='replace'))
