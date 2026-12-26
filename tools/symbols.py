"""symbols.py BUILD DIS: required functions present or absent, no scatter/gather in the prefill code, no lossy register saves."""
import re, subprocess, sys
from pathlib import Path
n, dis = sys.argv[1:]; F, k = {}, None
for l in open(dis):
    m = re.match(r'[0-9a-f]+ <(.+)>:', l)
    if m: k = m[1]; F[k] = False
    elif k and re.search(r'vgather|vscatter', l): F[k] = True
on = not n.startswith(('base', 'donor')); must = ['sc3_prefill_batch', 'sc3_p3_worker_fn']
opt = 'sc3_pf_swiglu_scalar sc3_pf_swiglu_table_build sc3_pf_swiglu_hvx_core sc3_pf_swiglu_run sc3_pf_pool_swiglu_run sc3_p3_run_pf_swiglu_work sc3_p3_run_pf_tabbuild_work sc3_m5_hmx_batch sc3_hmx_prefill_multi_gemm sc3_pf_pool_rmsnorm_run sc3_p3_run_pf_rmsnorm_work sc3_p3_run_pf_stage3_work sc3_p3_run_pf_mb_work'.split()
work = ['sc3_p3_run_pf_swiglu_work', 'sc3_p3_run_pf_tabbuild_work', 'sc3_p3_run_pf_rmsnorm_work', 'sc3_p3_run_pf_stage3_work', 'sc3_p3_run_pf_mb_work', 'sc3_p3_run_pf_ab_work']
bad = [f'missing {s}' for s in must+(opt if on else []) if s not in F]+([] if on else [f'unexpected {s}' for s in work if s in F])
if on and ('sc3_p3_run_pf_ab_work' in F) != ('q8' in n): bad.append('kind-15 worker present only in q8 builds')
bad += [f'scatter/gather in {s}' for s, v in F.items() if v and re.search(r'sc3_(pf|p3|m5|hmx|prefill)', s)]
sp = subprocess.run([sys.executable, '-B', Path(__file__).parent/'spill.py', dis], capture_output=True, text=True).stdout
if not sp.rstrip().endswith('{}'): bad.append('lossy register saves '+sp[-200:].strip())
print(f'{n}: {len(F)} functions,', 'BAD '+str(bad) if bad else 'required functions right'); sys.exit(bool(bad))
