"""funcs.py A.dis B.dis: functions of two libraries (hexagon-llvm-objdump -d --no-show-raw-insn), addresses left out: same, changed, only in one."""
import re, sys
def rd(p):
    f, k = {}, None
    for l in open(p):
        m = re.match(r'[0-9a-f]+ <(.+)>:', l)
        if m: k = m[1]; f.setdefault(k, []); continue
        m = re.match(r'\s*[0-9a-f]+:\s(.*)', l)
        if k and m: f[k].append(re.sub(r'0x[0-9a-f]+ (?=<)', '', m[1].strip()))
    return f
a, b = rd(sys.argv[1]), rd(sys.argv[2]); assert len(a) > 100 and len(b) > 100 and min(sum(map(len, f.values())) for f in (a, b)) > 20 * len(a), 'no instructions read'
ch = sorted(k for k in a if k in b and a[k] != b[k])
print(f'{sum(map(len, a.values()))} and {sum(map(len, b.values()))} lines; {len(a)} and {len(b)} functions, {sum(a[k] == b[k] for k in a if k in b)} the same; changed: {ch}; only in the first: {sorted(set(a) - set(b))}; only in the second: {sorted(set(b) - set(a))}')
