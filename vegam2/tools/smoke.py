"""smoke.py FOLDER LAUNCHER : does this VEGAM package behave? Run from a copy in another place. Exit code 0 only if everything passes."""
import subprocess,sys,time,re,os,chess,shutil,tempfile
L=os.path.join(sys.argv[1],sys.argv[2]); bad=[]
class E:
    def __init__(s,env=None,args=()):
        s.p=subprocess.Popen([L,*args],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/',env={**os.environ,**(env or {})}); s.say('uci'); s.head=s.until('uciok',60); s.say('isready'); s.ready=s.until('readyok',180)
    def say(s,x): s.p.stdin.write(x+'\n'); s.p.stdin.flush()
    def until(s,k,t=30):
        o=[]; e=time.time()+t
        for l in s.p.stdout:
            o.append(l)
            if l.startswith(k): return o
            if time.time()>e: break
        raise RuntimeError('no %s: %s'%(k,''.join(o[-5:])))
    def go(s,pos,lim,t=30): s.say('position '+pos); a=time.time(); s.say('go '+lim); o=s.until('bestmove',t); return o[-1].split()[1],time.time()-a,o
    def end(s): s.say('quit'); return s.p.wait(20)
def check(n,ok,info=''): print(('PASS ' if ok else 'FAIL ')+n,info,flush=True); (ok or bad.append(n))
legal=lambda m,fen=chess.STARTING_FEN,c=False: chess.Move.from_uci(m) in chess.Board(fen,chess960=c).legal_moves
e=E(); h=''.join(e.head); r=''.join(e.ready); check('name','id name VEGAM 2.0' in h); check('runs on its own card steps','TensorRT engine' in r and 'full-transfer graph ready' in r,' | '.join(x.strip() for x in e.ready if 'info string' in x)[:160])
m,t,o=e.go('startpos','movetime 1000'); n=int(re.findall(r' nodes (\d+)',''.join(o))[-1]); check('one second of thinking',legal(m) and .9<t<1.3,f'{m} {t:.2f} s, {n} positions')
m,t,_=e.go('startpos','wtime -50 btime -50 winc 0 binc 0'); check('negative clock',legal(m) and t<1,f'{t:.2f} s')
m,t,_=e.go('startpos moves e2e4','wtime 1000 btime 120 winc 0 binc 0'); check('almost no time',legal(m,'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1') and t<.12,f'{t*1000:.0f} ms of 120')
m,t,_=e.go('startpos','wtime 60000 btime 60000 winc 600 binc 600'); check('normal clock',legal(m) and .2<t<8,f'{t:.2f} s')
m,_,o=e.go('fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1','nodes 200'); check('mate in one',m=='d1d8')
f='7k/5Q2/6K1/8/8/8/8/8 b - - 0 1'; m,t,_=e.go('fen '+f,'nodes 50'); check('stalemate on the board answers',m in('0000','a1a1','(none)'),m)
f='rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3'; m,_,_=e.go('fen '+f,'nodes 300'); check('en passant position',legal(m,f),m)
e.say('position fen this is not a position'); e.say('go nodes 10'); time.sleep(.5); m,_,_=e.go('startpos','nodes 100'); check('survives a broken position',legal(m))
e.say('position startpos'); e.say('go infinite'); time.sleep(.6); a=time.time(); e.say('stop'); e.until('bestmove'); check('stop',time.time()-a<.25,f'{1000*(time.time()-a):.0f} ms')
e.say('setoption name Ponder value true'); e.say('position startpos moves e2e4 e7e5'); e.say('go ponder wtime 5000 btime 5000'); time.sleep(.5); e.say('ponderhit'); o=e.until('bestmove'); check('ponder',len(o[-1].split())>=2)
e.say('setoption name Ponder value false'); e.say('setoption name UCI_Chess960 value true'); f='bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9'; m,_,_=e.go('fen '+f,'nodes 300'); check('Chess960',legal(m,f,True),m); e.say('setoption name UCI_Chess960 value false')
e.say('setoption name Threads value 3'); m,_,_=e.go('startpos','nodes 2000'); check('3 threads',legal(m)); check('ends cleanly',e.end()==0)
if len(sys.argv)<4:
    e=E({'NEXT_PROVIDER':'cuda'}); m,t,o=e.go('startpos','nodes 400'); check('without the card steps (plain CUDA)',legal(m) and 'CUDA' in ''.join(e.ready),f'{m} {t:.1f} s'); e.end()
    e=E({'NEXT_PROVIDER':'cpu'}); m,t,o=e.go('startpos','nodes 60',120); check('without a graphics card',legal(m),f'{m} {t:.1f} s'); e.end()
if len(sys.argv)<4:
    for gone in ('libvegam.so','model.trt.engine'):   # a damaged or foreign copy must still play
        T=tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(sys.argv[1]))); D=T+'/copy'; subprocess.run(['cp','-r','--reflink=auto',sys.argv[1],D],check=True); os.remove(D+'/'+gone); L=os.path.join(D,sys.argv[2]); e=E(); m,t,_=e.go('startpos','nodes 400'); check(gone+' missing: still plays',legal(m) and e.end()==0,m); shutil.rmtree(T)
print('FAILED: '+', '.join(bad) if bad else 'all checks passed'); sys.exit(bool(bad))
