import sys, os, json, struct, math
D=sys.argv[1]
def readwav(p):
    b=open(p,'rb').read(); i=12
    while i<len(b):
        cid=b[i:i+4]; sz=struct.unpack('<I',b[i+8-4:i+8])[0]
        if cid==b'fmt ': tag,ch,sr,_,_,bits=struct.unpack('<HHIIHH',b[i+8:i+24])
        if cid==b'data':
            n=sz//4; v=struct.unpack('<%df'%n,b[i+8:i+8+4*n]); return sr,v[0::2],v[1::2]
        i+=8+sz+(sz&1)
for l in open(os.path.join(D,'static_pick.jsonl')):
    az,fn,mx,prompt=json.loads(l)
    sr,L,R=readwav(os.path.join(D,'wav',fn.split('/',1)[1].replace('/','_')))
    # 1-s block with most energy
    blk=sr; best=max(range(0,len(L)-blk,blk//2),key=lambda s:sum(x*x for x in L[s:s+blk:8]))
    l=L[best:best+blk]; r=R[best:best+blk]
    # pre-emphasis to sharpen correlation
    l=[l[i]-0.97*l[i-1] for i in range(1,len(l))]; r=[r[i]-0.97*r[i-1] for i in range(1,len(r))]
    M=40; cc={}
    for k in range(-M,M+1):
        cc[k]=sum(l[i]*r[i+k] for i in range(M,len(l)-M,2))
    lag=max(cc,key=cc.get)  # lag>0: right lags left => source on the LEFT
    el=sum(x*x for x in L)+1e-12; er=sum(x*x for x in R)+1e-12
    print(f"scene? az(atan2(y,x))={az:7.1f} pos={mx} ITD={lag/sr*1e6:7.0f}us ILD(L-R)={10*math.log10(el/er):5.1f}dB {fn.split('/')[1]} {prompt}")
