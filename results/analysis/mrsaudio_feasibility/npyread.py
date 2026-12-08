import ast, struct, sys
def load(p):
    b=open(p,'rb').read()
    assert b[:6]==b'\x93NUMPY'
    hl=struct.unpack('<H',b[8:10])[0]; h=ast.literal_eval(b[10:10+hl].decode()); data=b[10+hl:]
    fmt={'<f8':'d','<f4':'f'}[h['descr']]
    n=len(data)//struct.calcsize(fmt); v=struct.unpack('<%d%s'%(n,fmt),data)
    return h, v
if __name__=='__main__':
    import wave
    for p in sys.argv[1:]:
        if p.endswith('.wav'):
            b=open(p,'rb').read(); i=12
            while i<len(b):
                cid=b[i:i+4]; sz=struct.unpack('<I',b[i+4:i+8])[0]
                if cid==b'fmt ': tag,ch,sr,_,_,bits=struct.unpack('<HHIIHH',b[i+8:i+24])
                if cid==b'data': print(p,'tag',tag,'ch',ch,'sr',sr,'bits',bits,'dur',round(sz/(ch*bits//8)/sr,3)); break
                i+=8+sz+(sz&1)
        else:
            h,v=load(p); print(p,h); sh=h['shape']; c=sh[-1] if len(sh)>1 else 1
            rows=[v[i*c:(i+1)*c] for i in range(len(v)//c)]
            for r in rows[:3]+rows[-2:]: print('  ',[round(x,3) for x in r])
