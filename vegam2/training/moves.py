"""The 1,858 moves of Lc0's policy, read from the engine source: from square, to square, promotion (0 none or knight, 2 queen, 3 rook, 4 bishop), castling (filled in per position)."""
import os,re,numpy as np
text=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','engine','src','neural','encoder.cc')).read()
MOVES=re.findall(r'"([a-h][1-8][a-h][1-8][qrb]?)"',text.split('const char* kMoveStrs[] = {',1)[1].split('};',1)[0]); assert len(MOVES)==1858
square=lambda s:ord(s[0])-97+8*(int(s[1])-1)
MOVE_BASE=np.array([(square(s[:2]),square(s[2:4]),{'q':2,'r':3,'b':4}.get(s[4:],0),0) for s in MOVES],dtype=np.int64)
