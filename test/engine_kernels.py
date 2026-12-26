"""engine_kernels.py: the loader's list of engine kernels must equal the engine's own; print which pairs the engine cannot run yet."""
import re, sys
from pathlib import Path
d = Path(__file__).resolve().parents[1]/'candidate/engine/sc2'
k = (d/'sc3_session_dsp/sc3_quasar_kern.c').read_text(); i = k.index('uint32_t sc3_qk_tile_bytes('); fn = k[i:k.index('\n}', i)]
E = {int(x) for x in re.findall(r'case (\d+)u?:', fn)}
if 'SC3_MODE_BF16_PROBE' in fn: E.add(701)
if 'SC3_MODE_F32_PROBE' in fn: E.add(702)
L = {int(x) for x in re.search(r'engine_kernels\[\] = \{([^}]*)\}', (d/'sc3_fmt_pack.h').read_text())[1].split(',')}
P = [(n, int(a), int(b)) for n, a, b in re.findall(r'\{\d+, "(\w+)", (\d+), (\d+),', (d/'sc3_kern_pairs.h').read_text())]
print('engine runs fast and compact:', ' '.join(n for n, a, b in P if {a, b} <= E)); print('not in the engine yet:', ' '.join(f'{n}:{"/".join(str(x) for x in dict.fromkeys((a, b)) if x not in E)}' for n, a, b in P if not {a, b} <= E))
print('ENGINE KERNELS', 'PASS' if E == L else f'FAIL engine only {sorted(E-L)}, loader only {sorted(L-E)}'); sys.exit(E != L)
