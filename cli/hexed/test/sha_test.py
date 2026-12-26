"""sha_test.py PROGRAM: SHA-1 and SHA-256, with and without the processor's instructions, against Python's hashlib: every length up to 200 bytes in steps, and larger ones."""
import hashlib, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
r = random.Random(7); sizes = list(range(0, 131)) + [183, 184, 185, 4095, 65537, 3000001]
def one(a):
    n, k, p = a; d = r.randbytes(n) if n < 1000 else bytes(range(251)) * (n // 251 + 1); d = d[:n]; o = subprocess.run([sys.argv[1], k, p], input=d, stdout=subprocess.PIPE).stdout.decode().strip()
    return o == (hashlib.sha1 if k == '1' else hashlib.sha256)(d).hexdigest() or (n, k, p, o)
with ThreadPoolExecutor(5) as x: res = list(x.map(one, [(n, k, p) for n in sizes for k in '12' for p in '01']))
bad = [q for q in res if q is not True]; print(f'{len(res) - len(bad)} of {len(res)} checks pass', bad[:3]); sys.exit(bool(bad))
