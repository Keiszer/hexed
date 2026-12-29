"""same_code.py OLD.dis NEW.dis: which functions of two libraries have other code (addresses and long constants left out), and how far the others moved. For the question whether a change of speed can come from the code at all"""
import collections, re, sys
def load(path):
    out, cur = collections.OrderedDict(), None
    for line in open(path, errors='replace'):
        m = re.match(r'^([0-9a-f]+) <(.*)>:', line)
        if m:
            name, i = m[2], 0
            while name in out: i += 1; name = f'{m[2]}#{i}'
            cur = []; out[name] = (int(m[1], 16), cur)
        elif cur is not None and ':' in line: cur.append(re.sub(r'##-?\d+', '##N', re.sub(r'0x[0-9a-f]{4,}', 'ADDR', re.sub(r'<[^>]*>', '', line.split(':', 1)[1].strip()))))
    return out
a, b = load(sys.argv[1]), load(sys.argv[2]); both = [k for k in a if k in b]; other = [k for k in both if a[k][1] != b[k][1]]
print(len(a), '->', len(b), 'functions; other code in', len(other))
for k in other: print(f'  {k[:60]}: {len(a[k][1])} -> {len(b[k][1])} lines')
print('only in the first:', ' '.join(k for k in a if k not in b) or '-'); print('only in the second:', ' '.join(k for k in b if k not in a) or '-')
print('moved by bytes, functions:', collections.Counter(b[k][0]-a[k][0] for k in both).most_common(6))
