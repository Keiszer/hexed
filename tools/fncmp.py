"""fncmp.py OLD.dis NEW.dis: which functions differ, ignoring addresses, encodings and constant-extended values."""
import re, sys
def fns(p):
    d, k = {}, None
    for l in open(p):
        m = re.match(r'[0-9a-f]+ <(.+)>:', l)
        if m: k = m[1]; d.setdefault(k, []); continue
        if k and '\t' in l:
            t = l.split('\t', 1)[1]; t = re.sub(r'^[0-9a-f ]+\t[0-9a-f]{8} ', '', t)
            d[k].append(t.strip())
    return d
norm = lambda L: [re.sub(r'<[^>]*>', '<>', re.sub(r'0x[0-9a-f]+', 'X', x)) for x in L]
a, b = fns(sys.argv[1]), fns(sys.argv[2])
same = [k for k in a if k in b and a[k] == b[k]]; addr = [k for k in a if k in b and a[k] != b[k] and norm(a[k]) == norm(b[k])]
diff = [k for k in a if k in b and norm(a[k]) != norm(b[k])]
print(f'functions old {len(a)} new {len(b)}: identical {len(same)}, only constants or addresses differ {len(addr)}, code differs {len(diff)}')
print(' code differs:', [(k, len(a[k]), len(b[k])) for k in diff][:20]); print(' only old:', [k for k in a if k not in b][:12]); print(' only new:', [k for k in b if k not in a][:12])
