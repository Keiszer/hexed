"""relocs.py LIBRARY...: every address stored in a Hexagon library has to lie inside its segments. Loaders of some NPUs (Snapdragon 8 Elite) refuse the whole library otherwise
("RX VA ... outside ELF segment"); others take it."""
import struct, sys
bad = 0
for p in sys.argv[1:]:
    b = open(p, 'rb').read(); u = lambda f, o: struct.unpack_from('<' + f, b, o); phoff, = u('I', 28); phn, = u('H', 44); seg = []; dyn = {}
    for i in range(phn):
        t, off, va, _, fz, mz, fl, _ = u('8I', phoff + 32 * i)
        if t == 1: seg.append((va, mz, off, fz))
        if t == 2:
            for k in range(fz // 8): a, v = u('2I', off + 8 * k); dyn.setdefault(a, v)
    at = lambda va: next(va - s[0] + s[2] for s in seg if s[0] <= va < s[0] + s[3]); inside = lambda va: any(s[0] <= va < s[0] + s[1] for s in seg); n = 0; out = []
    sym = lambda i: u('IIIBBH', at(dyn[6] + 16 * i)); name = lambda o: b[at(dyn[5] + o):].split(b'\0', 1)[0].decode()
    for tab, size in ((7, 8), (23, 2)):
        if tab not in dyn: continue
        for k in range(dyn[size] // 12):
            o, info, add = u('IIi', at(dyn[tab]) + 12 * k); ty, s = info & 255, info >> 8; n += 1; v = (add + (sym(s)[1] if s else 0)) & 0xFFFFFFFF; undefined = s and sym(s)[5] == 0
            if not inside(o) or (not undefined and not inside(v)): out.append('type %d at 0x%x -> 0x%x %s' % (ty, o, v, name(sym(s)[0]) if s else ''))
    bad += bool(out); print('RELOCS', 'FAIL' if out else 'PASS', p.split('/')[-1], '%d entries' % n, *out[:12], sep='\n  ' if out else ' ')
sys.exit(bad > 0)
