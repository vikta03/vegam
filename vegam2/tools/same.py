"""same.py NODES LAUNCHER[,OPTION=VALUE..] ... : one thread, fixed evaluations: best move, score and visits of the first moves, to see whether two programs search identically."""
import subprocess,sys,re
F=['startpos','fen r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 w - - 4 9','fen 2r3k1/1p3pp1/p3p2p/3pP3/3P1P2/1P2Q1P1/P5KP/2R1q3 w - - 0 30','fen 8/5pk1/4p1p1/3pP2p/3P1P1P/1r2K1P1/1P6/R7 w - - 3 41','fen 8/8/4k3/8/2K5/8/3Q4/8 w - - 0 1','startpos moves e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4']
R=[]
for a in sys.argv[2:]:
    c,*o=a.split(','); t=''.join('setoption name %s value %s\n'%tuple(x.split('=')) for x in ['Threads=1','SmartPruningFactor=0','VerboseMoveStats=true']+o)
    t='uci\n'+t+'isready\n'; p=subprocess.Popen([c],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True); p.stdin.write(t); p.stdin.flush(); out=[]
    for f in F:
        p.stdin.write(f'ucinewgame\nposition {f}\ngo nodes {sys.argv[1]}\n'); p.stdin.flush(); v=[]
        for l in p.stdout:
            if l.startswith('info string') and ' N: ' in l: v.append(tuple(re.findall(r'string (\S+) .*N: +(\d+).*\(Q: +(\S+)\)',l)[0]) if re.search(r'\(Q: +(\S+)\)',l) else l[12:60])
            if l.startswith('bestmove'): out.append((l.split()[1],v)); break
    p.stdin.write('quit\n'); p.stdin.flush(); p.wait(20); R.append(out)
for a,r in zip(sys.argv[2:],R):
    print(a.split('/')[-2:], 'identical to the first' if r==R[0] else 'different: '+str([x[0]==y[0] for x,y in zip(r,R[0])]))
    for (m,v) in r: print('   ',m,v[-5:-1])
