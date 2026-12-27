"""act_list.py: C text with every kernel the loader can pick (docs/kernel-pairs.tsv by way of sc3_kern_pairs.h, and the choices in sc3_fmt_pack.h) and every other one the engine has, for act_main.c. Read from the sources,
never by hand: 757 and its relatives were once missing here, and the fast input preparation was wrong for them (2026-12-27). Fails if a table names a kernel that the engine's list lacks."""
import os, re, sys
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../candidate/engine/sc2/'); pairs = open(S+'sc3_kern_pairs.h').read(); pack = open(S+'sc3_fmt_pack.h').read()
rows = re.findall(r'\{\s*(\d+),\s*"([^"]+)",\s*(-?\d+),\s*(-?\d+),', pairs); have = [int(x) for x in re.search(r'engine_kernels\[\]\s*=\s*\{([^}]*)\}', pack)[1].split(',')]
body = pack[re.search(r'static int pick\w*\(', pack).start():pack.index('static int engine_has(')] # the choices a version of the DSP changes
want = {int(x) for r in rows for x in r[2:]} | {int(x) for x in re.findall(r'(?<![\w.])[67]\d\d(?!\w)', re.sub(r'/\*.*?\*/', '', body))}; want = {m for m in want if 500 <= m != 900}
lost = sorted(want - set(have))
if len(rows) < 15 or len(want) < 15 or lost: sys.exit(f'act_list: {len(rows)} rows, {len(want)} picks, not in the engine: {lost}')
print('static const uint32_t M[] = { ' + ', '.join(map(str, sorted(want) + sorted(set(have) - want))) + f' }}; enum {{ N_PICKS = {len(want)} }};')
