"""Error of the engine's scores per token beside how much the exact reference moves for a 1e-7 change of its input. usage: DIR N nudge..."""
import sys,array,math
o,n=sys.argv[1],int(sys.argv[2]); V=248320
def rd(p,at): f=open(p,'rb'); f.seek(at); a=array.array('f'); a.frombytes(f.read(4*V)); return a
def e(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/sum(y*y for y in b))
for t in range(n):
    b=rd(o+'/h.bin',16+4*t*(V+2048)+8192); print('token %2d engine %.1e | reference moved'%(t,e(rd(o+'/s.bin',16+4*n+4*V*t),b)),*('%.1e'%e(rd(o+'/h.'+k,16+4*t*(V+2048)+8192),b) for k in sys.argv[3:]))
