"""subset.py MIXED ALONE...: every step/state line of a block running alone must be in the mixed run."""
import sys
from pathlib import Path
rd = lambda d: [l.split() for l in (Path(d)/'steps.txt').read_text().splitlines()]
mixed = rd(sys.argv[1]); bad = 0; seen = 0
for d in sys.argv[2:]:
    a = rd(d); kinds = {l[1] for l in a}; m = [l for l in mixed if l[1] in kinds]; seen += len(a)
    diff = [x for x, y in zip(a, m) if x != y]; bad += len(diff) + abs(len(a) - len(m))
    per = {k: (sum(x[1] == k for x in diff), sum(x[1] == k for x in a)) for k in sorted(kinds)}
    print(Path(d).name, 'different/total:', ' '.join(f'{k} {n}/{t}' for k, (n, t) in per.items()))
assert seen == len(mixed), (seen, len(mixed))
print('SUBSET_' + ('FAIL' if bad else 'PASS')); sys.exit(bad != 0)
