# Template-density scan (V5): 9,037,056 templates x 2^20 samples = 9.476T hashes.\n# Source: sha256d_template_density_v5.py (GPU/CUDA required). Self-test: --self-test.\n#!/usr/bin/env python3
"""V5: independent template-density experiment. No wallet, network or historical files.
Run --self-test first; then --hours 7.5 --min-hours 7 --workers 4.
Requires numpy, numba with working CUDA, scipy. Optional pandas/pyarrow for parquet.
"""
import argparse, concurrent.futures as cf, csv, hashlib, json, math, os, struct, sys, time, zipfile
from pathlib import Path
import numpy as np
from numba import cuda, uint32

K = np.array([
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2],dtype=np.uint32)
IV=(0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19)
BITS=(8,12,16,20,24,28,32); FRACS=(.10,.05,.01,.005)
N=1<<20; DISC=1<<18; VALID=N-DISC; CHECK=128; MICRO=16; CHUNK=1<<16; THREADS=128; PER_THREAD=4
MASK=0xffffffff; VERSION='V5.1'; SEED=20261127

def rr(x,n): return ((x>>n)|(x<<(32-n)))&MASK

def compress_cpu(state, block):
    w=list(struct.unpack('>16I',block)); a,b,c,d,e,f,g,h=state
    for i in range(64):
        if i>=16:
            x=w[i-15]; y=w[i-2]
            w.append((w[i-16]+(rr(x,7)^rr(x,18)^(x>>3))+w[i-7]+(rr(y,17)^rr(y,19)^(y>>10)))&MASK)
        t1=(h+(rr(e,6)^rr(e,11)^rr(e,25))+((e&f)^((~e)&g))+int(K[i])+w[i])&MASK
        t2=((rr(a,2)^rr(a,13)^rr(a,22))+((a&b)^(a&c)^(b&c)))&MASK
        a,b,c,d,e,f,g,h=(t1+t2)&MASK,a,b,c,(d+t1)&MASK,e,f,g
    return tuple((x+y)&MASK for x,y in zip(state,(a,b,c,d,e,f,g,h)))

@cuda.jit(device=True,inline=True)
def rotr(x,n): return uint32((x>>n)|(x<<(32-n)))

@cuda.jit(device=True,inline=True)
def bswap(x):
    return uint32(((x&uint32(0xff))<<24)|((x&uint32(0xff00))<<8)|((x>>8)&uint32(0xff00))|(x>>24))

@cuda.jit(device=True)
def compress_gpu(s,w):
    kk=cuda.const.array_like(K)
    a,b,c,d,e,f,g,h=s[0],s[1],s[2],s[3],s[4],s[5],s[6],s[7]
    for i in range(64):
        j=i&15
        if i>=16:
            x=w[(i-15)&15]; y=w[(i-2)&15]
            w[j]=uint32(uint32(w[j]+(rotr(x,7)^rotr(x,18)^(x>>3)))+uint32(w[(i-7)&15]+(rotr(y,17)^rotr(y,19)^(y>>10))))
        t1=uint32(uint32(uint32(h+(rotr(e,6)^rotr(e,11)^rotr(e,25)))+((e&f)^((~e)&g)))+uint32(kk[i]+w[j]))
        t2=uint32((rotr(a,2)^rotr(a,13)^rotr(a,22))+((a&b)^(a&c)^(b&c)))
        h=g; g=f; f=e; e=uint32(d+t1); d=c; c=b; b=a; a=uint32(t1+t2)
    s[0]=uint32(s[0]+a); s[1]=uint32(s[1]+b); s[2]=uint32(s[2]+c); s[3]=uint32(s[3]+d)
    s[4]=uint32(s[4]+e); s[5]=uint32(s[5]+f); s[6]=uint32(s[6]+g); s[7]=uint32(s[7]+h)

@cuda.jit(device=True)
def hash_gpu(mid,tail,idx,nonce,s,w):
    for i in range(8): s[i]=mid[idx,i]
    for i in range(16): w[i]=uint32(0)
    w[0]=tail[idx,0]; w[1]=tail[idx,1]; w[2]=tail[idx,2]; w[3]=bswap(nonce)
    w[4]=uint32(0x80000000); w[15]=uint32(640)
    compress_gpu(s,w)
    for i in range(8): w[i]=s[i]
    w[8]=uint32(0x80000000)
    for i in range(9,15): w[i]=uint32(0)
    w[15]=uint32(256)
    s[0]=uint32(0x6a09e667); s[1]=uint32(0xbb67ae85); s[2]=uint32(0x3c6ef372); s[3]=uint32(0xa54ff53a)
    s[4]=uint32(0x510e527f); s[5]=uint32(0x9b05688c); s[6]=uint32(0x1f83d9ab); s[7]=uint32(0x5be0cd19)
    compress_gpu(s,w)

@cuda.jit
def digest_test(mid,tail,nonces,out):
    i=cuda.grid(1)
    if i<nonces.size:
        s=cuda.local.array(8,uint32); w=cuda.local.array(16,uint32)
        hash_gpu(mid,tail,i,nonces[i],s,w)
        for j in range(8): out[i,j]=s[j]

@cuda.jit
def count_kernel(mid,tail,offset,stride,start,length,phase,out):
    tid=cuda.grid(1); per=(length+PER_THREAD-1)//PER_THREAD
    idx=tid//per; pos=(tid%per)*PER_THREAD
    if idx>=mid.shape[0]: return
    s=cuda.local.array(8,uint32); w=cuda.local.array(16,uint32)
    for i in range(PER_THREAD):
        if pos+i<length:
            nonce=uint32(offset[idx]+uint32(uint32(start+pos+i)*stride[idx]))
            hash_gpu(mid,tail,idx,nonce,s,w)
            # Bitcoin interprets digest as little-endian uint256. Top word is byte-swapped last digest word.
            q=bswap(s[7])
            if q<uint32(1<<24):
                cuda.atomic.add(out,(idx,phase,0),1)
                if q<uint32(1<<20):
                    cuda.atomic.add(out,(idx,phase,1),1)
                    if q<uint32(1<<16):
                        cuda.atomic.add(out,(idx,phase,2),1)
                        if q<uint32(1<<12):
                            cuda.atomic.add(out,(idx,phase,3),1)
                            if q<uint32(1<<8):
                                cuda.atomic.add(out,(idx,phase,4),1)
                                if q<uint32(1<<4):
                                    cuda.atomic.add(out,(idx,phase,5),1)
                                    if q==0: cuda.atomic.add(out,(idx,phase,6),1)

def template(i,domain):
    # Independent deterministic SHAKE streams; no real historical headers or holdout.
    raw=hashlib.shake_256(struct.pack('<QQQ',SEED,domain,i)).digest(84)
    header=bytearray(raw[:76]); family=(i//8)%2
    if family==1:
        header[:4]=struct.pack('<I',0x20000000 | (int.from_bytes(raw[:4],'little')&0x1fffe000))
        header[24:36]=bytes(12) # previous hash leading zero bytes (synthetic, not a valid chain)
        header[68:76]=struct.pack('<II',1700000000+i%100000000,0x170fffff)
    offset,stride=struct.unpack('<II',raw[76:84]); return bytes(header),offset,stride|1

def prep(args):
    start,count,domain=args; mids=[]; tails=[]; offsets=[]; strides=[]
    for i in range(start,start+count):
        h,a,b=template(i,domain); mids.append(compress_cpu(IV,h[:64])); tails.append(struct.unpack('>3I',h[64:76])); offsets.append(a); strides.append(b)
    return tuple(np.asarray(x,dtype=np.uint32) for x in (mids,tails,offsets,strides))

def run_micro(arrays, disc=DISC,total=N,chunk=CHUNK):
    mid,tail,offset,stride=map(cuda.to_device,arrays)
    out=cuda.to_device(np.zeros((len(arrays[0]),2,len(BITS)),dtype=np.int32))
    for phase,(lo,hi) in enumerate(((0,disc),(disc,total))):
        for start in range(lo,hi,chunk):
            length=min(chunk,hi-start); grid=(len(arrays[0])*((length+PER_THREAD-1)//PER_THREAD)+THREADS-1)//THREADS
            count_kernel[grid,THREADS](mid,tail,offset,stride,start,length,phase,out)
            cuda.synchronize() # short launches for Windows; no silent CPU fallback
    return out.copy_to_host()

def self_test():
    # Full 256-bit comparison, including nonce byte order, two template families, boundary nonces.
    idxs=[0,8,1,9,2,10,3,11]; nonces=np.array([0,1,0xffffffff,0x12345678,0x80000000,0x01020304,7,65535],dtype=np.uint32)
    arrays=[prep((i,1,99)) for i in idxs]; mid=np.concatenate([a[0] for a in arrays]); tail=np.concatenate([a[1] for a in arrays]); out=np.zeros((len(idxs),8),np.uint32)
    dev=cuda.to_device(out); digest_test[1,32](cuda.to_device(mid),cuda.to_device(tail),cuda.to_device(nonces),dev); out=dev.copy_to_host()
    for i,n,row in zip(idxs,nonces,out):
        h,_,_=template(i,99); expected=hashlib.sha256(hashlib.sha256(h+struct.pack('<I',int(n))).digest()).digest()
        assert struct.pack('>8I',*map(int,row))==expected,('digest mismatch',i)
    arr=prep((0,2,98)); got=run_micro(arr,disc=128,total=512,chunk=64); expect=np.zeros_like(got)
    for i in range(2):
        h,a,b=template(i,98)
        assert len({(a+j*b)&MASK for j in range(512)})==512
        for j in range(512):
            z=hashlib.sha256(hashlib.sha256(h+struct.pack('<I',(a+j*b)&MASK)).digest()).digest(); v=int.from_bytes(z,'little')
            for k,bits in enumerate(BITS): expect[i,int(j>=128),k]+=v<(1<<(256-bits))
    assert np.array_equal(got,expect),(got,expect)
    # Verify the exact tail used for inference and positive/null controls (no hash manipulation).
    from scipy.stats import binomtest
    assert binomtest(100,1000,.005,alternative='greater').pvalue<1e-20
    assert binomtest(5,1000,.005,alternative='greater').pvalue>.05
    print('SELF TEST PASSED: full SHA256d/hashlib, little endian, disjoint nonce, count kernel, statistical controls',flush=True)

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,path)

def batch_path(root,b): return root/f'batch_{b:07d}.npz'

def save_batch(root,b,counts,seconds,signature):
    path=batch_path(root,b); tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,counts=counts,seconds=np.float64(seconds),batch=np.int64(b),signature=np.array(signature)); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def load_batch(root,b,signature):
    with np.load(batch_path(root,b),allow_pickle=False) as z:
        c=z['counts']; seconds=float(z['seconds']); assert int(z['batch'])==b and str(z['signature'])==signature
        assert c.shape==(CHECK,2,len(BITS)) and c.dtype==np.int32 and np.all(c>=0) and np.all(c[:,:,1:]<=c[:,:,:-1])
        assert np.all(c[:,0,0]<=DISC) and np.all(c[:,1,0]<=VALID) and seconds>0
    return c,seconds

def run_batch(pool,b,domain):
    jobs=[(b*CHECK+j,MICRO,domain) for j in range(0,CHECK,MICRO)]
    return np.concatenate([run_micro(x) for x in pool.map(prep,jobs)])

def rank_indices(c,ids,model,frac):
    # Stable ties using independent template-id hash, never validation outcomes.
    tie=np.array([int.from_bytes(hashlib.blake2b(struct.pack('<Q',int(i)),digest_size=8).digest(),'little') for i in ids],np.uint64)
    score=c[:,0,model]; secondary=c[:,0,1 if model!=1 else 0]
    return np.lexsort((tie,-secondary,-score))[:max(1,int(len(ids)*frac))]

def measure(c,sel,bits_i):
    from scipy.stats import binomtest
    total=int(c[:,1,bits_i].sum()); hit=int(c[sel,1,bits_i].sum()); q=len(sel)/len(c); expected=total*q
    if total:
        p=float(binomtest(hit,total,q,alternative='greater').pvalue); ci=binomtest(hit,total).proportion_ci(.95)
        lo=float(ci.low/q); hi=float(ci.high/q); lift=hit/expected
    else: p=1.; lo=hi=lift=None
    return dict(templates=len(c),selected=len(sel),hits=hit,total_hits=total,expected_conditional=expected,lift_vs_all=lift,ci95_low=lo,ci95_high=hi,p=p)

def analyze(root,meta,counts):
    from scipy.stats import binomtest, chi2
    ids=np.arange(len(counts)); split=ids%8; groups=[ids[split<2],ids[(split>=2)&(split<5)],ids[split>=5]]
    train=groups[0]; primary_k=BITS.index(20); frac=.005
    candidates=[]
    for model in (0,1,2):
        s=rank_indices(counts[train],train,model,frac); m=measure(counts[train],s,primary_k); candidates.append((m['lift_vs_all'] or 0,model))
    model=max(candidates,key=lambda t:(t[0],t[1]))[1]
    freeze={'training_templates':len(train),'score_bits':BITS[model],'primary_bits':20,'primary_fraction':frac,'candidate_training_lifts':candidates,'note':'Selection uses training only; validation ranking uses discovery counts only.'}
    path=root/'FROZEN_MODEL.json'
    if path.exists(): assert json.loads(path.read_text())==json.loads(json.dumps(freeze)), 'frozen model changed'
    else: atomic_json(path,freeze)
    rows=[]; validation=[counts[g] for g in groups[1:]]
    for f in FRACS:
        sels=[rank_indices(c,g,model,f) for c,g in zip(validation,groups[1:])]
        combined=np.concatenate(validation); combo=np.concatenate([sels[0],sels[1]+len(validation[0])]); assert len(validation[0])==len(validation[1]) and len(sels[0])==len(sels[1])
        for k,b in enumerate(BITS):
            r=measure(combined,combo,k); r.update(bits=b,fraction=f,group='pooled',primary=(f==frac and k==primary_k)); rows.append(r)
            for j in range(2):
                r=measure(validation[j],sels[j],k); r.update(bits=b,fraction=f,group=f'validation_{j+1}',primary=False); rows.append(r)
    # One prespecified pooled primary; all remaining 83 tests adjusted conservatively.
    second=[r for r in rows if not r['primary']]
    for r in rows: r['p_adjusted']=r['p'] if r['primary'] else min(1.,r['p']*len(second))
    primary=next(r for r in rows if r['primary']); reps=[r for r in rows if r['group']!='pooled' and r['fraction']==frac and r['bits']==20]
    primary['replication_positive']=all((r['lift_vs_all'] or 0)>1 for r in reps)
    primary['confirmed']=primary['p']<.05 and primary['replication_positive'] and (primary['ci95_low'] or 0)>1
    primary['target_100x_supported']=primary['confirmed'] and primary['ci95_low']>=100
    # Account for all pilot (discovery) work on validation templates; only selected ranges continued.
    ds=sum(int(c[:,0,primary_k].sum()) for c in validation); trials=sum(len(c)*DISC for c in validation)+primary['selected']*VALID
    cost={'discovery_hits':ds,'selected_validation_hits':primary['hits'],'policy_hashes':trials,'baseline_expected':trials/(2**20),'net_lift_vs_uniform':(ds+primary['hits'])/(trials/(2**20)),'excludes_measured_real_ASIC_overheads':True}
    # Overdispersion diagnostics by family and split (descriptive, not confirmatory).
    dispersion=[]
    for j,g in enumerate(groups):
        for family in (0,1):
            sub=counts[g[(g//8)%2==family],1,:]
            for k,b in enumerate(BITS):
                x=sub[:,k].astype(float); mu=VALID/(2**b); var=mu*(1-2.**(-b)); obs=float(x.var(ddof=1)) if len(x)>1 else 0.
                dispersion.append(dict(split=j,family=family,bits=b,n=len(x),mean=float(x.mean()),variance=obs,binomial_variance=var,variance_ratio=obs/var))
    # Independent random-null/positive synthetic controls at same selected fraction and expected count.
    rng=np.random.default_rng(SEED+999); total=max(1000,primary['total_hits']); q=primary['selected']/primary['templates']; p_alt=min(.999,q*100)
    control={}
    for label,prob in [('null',q),('positive_100x',p_alt)]:
        hit=rng.binomial(total,prob,200); rejects=sum(binomtest(int(h),total,q,alternative='greater').pvalue<.05 for h in hit)
        control[label]={'replicates':200,'conditional_total_hits':total,'probability':prob,'reject_fraction':rejects/200}
    result={'config':meta,'frozen_model':freeze,'primary':primary,'replications':reps,'cost':cost,'synthetic_statistical_controls':control,'limitations':['Synthetic headers only; not evidence at real network difficulty.','No physical ASIC or wall-clock energy comparison.','No perturbation experiment; separate future stage.','Confidence intervals unadjusted; secondary p values Bonferroni adjusted.','Hash-count policy ignores template generation and actual miner scheduling overhead.']}
    atomic_json(root/'V5_SUMMARY.json',result)
    for filename,records in [('V5_TESTS.csv',rows),('V5_DISPERSION.csv',dispersion)]:
        fields=list(dict.fromkeys(k for r in records for k in r));
        with (root/filename).open('w',newline='',encoding='utf-8') as f:
            wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(records)
    # Full template count records, no raw hashes, portable compressed archive.
    np.savez_compressed(root/'V5_TEMPLATE_COUNTS.npz',ids=ids,counts=counts,bits=np.array(BITS),split=np.array(split),family=(ids//8)%2)
    report=f'''# V5 template conditional density\n\nTemplates: {len(counts):,}\nHashes: {len(counts)*N:,}\nFrozen score: {BITS[model]} bits\nPrimary: top 0.5% at 20 bits, pooled independent validation groups\nHits: {primary['hits']} / expected {primary['expected_conditional']:.6g}\nLift: {primary['lift_vs_all']}\n95% CI: [{primary['ci95_low']}, {primary['ci95_high']}]\nP: {primary['p']:.8g}\nBoth groups positive: {primary['replication_positive']}\nConfirmed: {primary['confirmed']}\n100x supported by lower CI: {primary['target_100x_supported']}\nPolicy lift including discovery: {cost['net_lift_vs_uniform']:.6g}\n\nSee V5_SUMMARY.json and V5_TESTS.csv for limitations and full results.\n'''
    (root/'V5_REPORT.md').write_text(report,encoding='utf-8'); print(report,flush=True)
    with zipfile.ZipFile(root/'V5_COMPLETE.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for filename in ('V5_REPORT.md','V5_SUMMARY.json','V5_TESTS.csv','V5_DISPERSION.csv','V5_TEMPLATE_COUNTS.npz','FROZEN_MODEL.json','PLAN.json'):
            z.write(root/filename,filename)
    print('REPORT:',root/'V5_COMPLETE.zip',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--self-test',action='store_true'); p.add_argument('--hours',type=float,default=7.5); p.add_argument('--min-hours',type=float,default=7.0); p.add_argument('--workers',type=int,default=4); p.add_argument('--min-templates',type=int,default=16384); p.add_argument('--out',default='results/V5_TEMPLATE_DENSITY'); p.add_argument('--micro-pilot',action='store_true',help='Self-test then short GPU throughput check; no production results.'); args=p.parse_args()
    if not cuda.is_available(): sys.exit('CUDA unavailable. Activate project venv and check NVIDIA driver/Numba. No CPU fallback.')
    if not (args.hours>=args.min_hours>=0 and args.workers>=1 and args.min_templates>=CHECK): p.error('invalid hours/workers/templates')
    self_test()
    if args.self_test: return
    root=Path(args.out).resolve(); root.mkdir(parents=True,exist_ok=True); plan=root/'PLAN.json'
    signature=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        if plan.exists() and not args.micro_pilot:
            meta=json.loads(plan.read_text()); assert meta['signature']==signature,'script changed; use new --out'; assert meta['min_hours']==args.min_hours and meta['hours']==args.hours and meta['min_templates']==args.min_templates,'resume with original settings'
        else:
            timings=[]
            for i in range(3):
                t=time.perf_counter(); run_micro(prep((i*MICRO,MICRO,77))); timings.append(time.perf_counter()-t)
            rate=MICRO*N/min(timings); print('PILOT HASH/s:',round(rate), 'batch seconds:',timings,flush=True)
            if args.micro_pilot: return
            target=max(args.min_templates,math.ceil(rate*args.hours*3600*1.10/N)); batches=math.ceil(target/CHECK)
            meta={'version':VERSION,'signature':signature,'hours':args.hours,'min_hours':args.min_hours,'min_templates':args.min_templates,'pilot_hash_s':rate,'planned_batches':batches,'seed':SEED,'hashes_per_template':N,'check_templates':CHECK,'domain':1,'extension_rule':'Before analysis, extend only on measured active duration below min_hours; never inspect hits.'}
            atomic_json(plan,meta)
        target=meta['planned_batches']; b=0; active=0.; parts=[]
        # A single process per output directory is required; never run two concurrent copies.
        while True:
            while b<target:
                path=batch_path(root,b)
                if path.exists(): c,dt=load_batch(root,b,signature)
                else:
                    t=time.perf_counter(); c=run_batch(pool,b,1); dt=time.perf_counter()-t; save_batch(root,b,c,dt,signature)
                parts.append(c); active+=dt; b+=1
                rate=b*CHECK*N/active; eta=(target-b)*CHECK*N/rate/3600
                print(f'PROGRESS {b*CHECK}/{target*CHECK} {100*b/target:.3f}% | hashes {b*CHECK*N:,} | active {active/3600:.3f}h | {rate:,.0f} H/s | ETA {eta:.2f}h',flush=True)
            if active>=args.min_hours*3600: break
            # Extension is determined solely by measured time; outcomes never used.
            extra=max(1,math.ceil((args.min_hours*3600-active)*rate/(CHECK*N)*1.05)); target+=extra; meta['planned_batches']=target; atomic_json(plan,meta); print('TIME-ONLY EXTENSION:',extra,'batches',flush=True)
    meta['active_seconds']=active; analyze(root,meta,np.concatenate(parts))

if __name__=='__main__':
    import multiprocessing as mp
    mp.freeze_support(); main()
