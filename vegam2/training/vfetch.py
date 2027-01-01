"""Download Lc0 training archives in random order.  vfetch.py SPOOL [--sets test91 --jobs 16 --max-waiting 60 --archives N --since 2026-01 --seed 1]
SPOOL/state.json remembers what is done; SPOOL/DONE is written at the end."""
import argparse,concurrent.futures as cf,json,os,random,re,sys,threading,time,urllib.request
B='https://storage.lczero.org/files/training_data/'; UA={'User-Agent':'dataset-fetch/1.0'}; M=dict(zip('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(),range(1,13)))
def listing(s):
    h=urllib.request.urlopen(urllib.request.Request(B+s+'/',headers=UA),timeout=60).read().decode('utf8','replace'); u=dict(K=2**10,M=2**20,G=2**30); r=[]
    for n,d,z in re.findall(r'href="([^"/]+\.tar)">[^<]*</a>\s+(\S+) \S+\s+(\S+)',h):
        dd,mm,yy=d.split('-'); b=float(z[:-1])*u[z[-1]] if z[-1] in u else float(z); r.append((s,n,f'{yy}-{M[mm]:02d}',b))
    return [x for x in r if x[3]>2**20]      # tiny ones are empty
def main():
    p=argparse.ArgumentParser(); A=p.add_argument; A('spool'); A('--sets',default='test91'); A('--jobs',type=int,default=16); A('--max-waiting',type=int,default=60); A('--archives',type=int,default=0); A('--since',default=''); A('--smallest',action='store_true'); A('--seed',type=int,default=1); a=p.parse_args()
    f=[x for s in a.sets.split(',') for x in listing(s) if x[2]>=a.since]; print(f'{len(f)} archives, {sum(x[3] for x in f)/1e9:.0f} GB',flush=True)
    if a.spool=='list': return
    f.sort(); random.Random(a.seed).shuffle(f); f=sorted(f,key=lambda x:x[3]) if a.smallest else f; f=f[:a.archives or None]; os.makedirs(a.spool,exist_ok=True); st=a.spool+'/state.json'; done=set(json.load(open(st))) if os.path.exists(st) else set(); lock=threading.Lock(); t0=time.time(); got=[0]; bad=0; stop=threading.Event()
    def one(x):
        s,n,_,_=x; k=s+'/'+n
        if k in done: return
        while sum(y.endswith('.tar') for y in os.listdir(a.spool))>=a.max_waiting and not stop.is_set(): time.sleep(.5)
        for t in range(6):
            if stop.is_set(): return
            try:
                z=0
                with urllib.request.urlopen(urllib.request.Request(B+k,headers=UA),timeout=60) as r,open(f'{a.spool}/{n}.part','wb') as o:
                    want=int(r.headers['Content-Length'])
                    while d:=r.read(1<<20): o.write(d); z+=len(d)
                if z!=want: raise IOError(f'{z} of {want} bytes')
                break
            except Exception as e:
                if t==5: raise
                time.sleep(2**t)
        os.rename(f'{a.spool}/{n}.part',f'{a.spool}/{n}')
        with lock:
            done.add(k); got[0]+=z; json.dump(sorted(done),open(st+'.new','w')); os.replace(st+'.new',st)
            if len(done)%25==0: print(f'{len(done)}/{len(f)} archives, {got[0]/1e9:.1f} GB, {got[0]/1e6/(time.time()-t0):.0f} MB/s',flush=True)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for q in cf.as_completed([ex.submit(one,x) for x in f]):
            if q.exception():
                bad+=1; print('given up:',repr(q.exception()),flush=True)
                if bad>max(5,len(f)//50): stop.set(); print('too many failures, stopping',flush=True); break
    if stop.is_set(): sys.exit(1)
    open(a.spool+'/DONE','w').close(); print(f'finished: {got[0]/1e9:.2f} GB in {time.time()-t0:.0f} s, {bad} given up',flush=True)
if __name__=='__main__': main()
