"""speed.py SECONDS ROUNDS NAME=LAUNCHER[,OPTION=VALUE...] ... : searched positions per second in the real engine (UCI), same positions for all, one engine alive at a time, order reversed every round."""
import os,re,statistics as st,subprocess,sys,time
F=['startpos','fen r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 4 9','fen r2q1rk1/1b2bppp/p1n1pn2/1pp5/3P4/1P1BPN2/PB1N1PPP/R2Q1RK1 b - - 1 12','fen 2r3k1/1p3pp1/p3p2p/3pP3/3P1P2/1P2Q1P1/P5KP/2R1q3 w - - 0 30','fen 8/5pk1/4p1p1/3pP2p/3P1P1P/1r2K1P1/1P6/R7 w - - 3 41']
S,R=float(sys.argv[1]),int(sys.argv[2]); A=[x.split('=',1) for x in sys.argv[3:]]; res={n:{} for n,_ in A}; bat={}
for r in range(R):
    for n,c in (A if r%2==0 else A[::-1]):
        c,*o=c.split(','); p=subprocess.Popen([c],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env={**os.environ,'NEXT_PROFILE':'1'})
        def say(x): p.stdin.write(x+'\n'); p.stdin.flush()
        def until(k):
            last=''
            for l in p.stdout:
                if ' nodes ' in l and ' nps ' in l: last=l
                if l.startswith(k): return last
            raise SystemExit(n+' ended: '+p.stderr.read()[-600:])
        say('uci'); until('uciok'); [say('setoption name %s value %s'%tuple(x.split('=',1))) for x in o]; say('setoption name SmartPruningFactor value 0'); say('isready'); until('readyok')
        for i,f in enumerate(F):
            say('ucinewgame'); say('isready'); until('readyok'); say('position '+f); t=time.time(); say(f'go movetime {int(S*1000)}'); l=until('bestmove'); d=time.time()-t; k=int(re.search(r' nodes (\d+)',l)[1]); res[n].setdefault(i,[]).append(k/d)
        say('quit'); e=p.communicate(timeout=20)[1]; c=b=0; us=0.
        for m in re.finditer(r'batch (\d+) calls (\d+) inference_us ([\d.e+]+)',e): b+=int(m[1])*int(m[2]); c+=int(m[2]); us+=float(m[3])
        if c: bat[n]=(b/c,us/c)
b=A[0][0]
for n,_ in A:
    q=[st.mean(res[n][i]) for i in range(len(F))]; print(f"{n:12s} {st.mean(q):7.0f} positions/s   {st.mean(x/st.mean(res[b][i]) for i,x in enumerate(q)):.3f}x   each: "+' '.join(f'{x:.0f}' for x in q)+(f'   {bat[n][0]:.2f} rows per batch, {bat[n][1]:.0f} us each' if n in bat else ''))
