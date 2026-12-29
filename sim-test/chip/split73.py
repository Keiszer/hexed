#!/usr/bin/env python3
"""split73.py IN.inc OUT.inc [--check]: the hand-scheduled vector loops for v73, whose HVX takes one shift a packet where v79 and v81 take two.

The generated loops (sim-test/iq3, sim-test/iq2) are scheduled for two vector shifts a packet; v73's assembler refuses such a packet ("HVX resource use
violation"). Each refused packet gets one vector instruction X moved out into a packet of its own, in front of the rest or behind it, so that every
instruction still reads what it read before:
  behind     X reads nothing the rest writes; stores of its result as .new go with it, and so does the packet's :endloop0
  in front   the rest reads nothing X writes; their stores of its result as .new store the register
  renamed    X writes a register T in front that is dead there (liveness over the function's loops), and the rest copies T to X's register
X is never a memory access and never reads a .tmp load of the rest; a packet with a jump is not split. What the assembler still refuses is split again,
up to 4 rounds; anything left is an error. A loop takes one more packet for each split one: slower than a schedule made for v73, never other results.

Needs the Hexagon tools (HEXAGON_SDK_ROOT); FEX runs them on an ARM host. --check: only count the refused packets of IN."""
import os, re, subprocess, sys, tempfile

SHIFTY = ('vlsr', 'vasr', 'vasl', 'vrotr', 'vror', 'vlut32', 'vlut16', 'vshuff', 'vdeal', 'vnormamt', 'vcl0', 'vpopcount', 'vsplat', 'vdelta', 'vrdelta', 'valign', 'vlalign', 'vpack', 'vunpack', 'vsxt', 'vzxt')
PACKET = re.compile(r'^(\s*)\{(.*)\}(\s*:endloop\d)?(\s*)$', re.S)

def tools():
    sdk = os.environ.get('HEXAGON_SDK_ROOT') or sys.exit('split73: HEXAGON_SDK_ROOT is not set')
    cc = [os.path.join(os.environ.get('HEXAGON_TOOLS_ROOT') or os.path.join(sdk, 'tools/HEXAGON_Tools/21.0.04'), 'Tools/bin/hexagon-clang')]
    if os.uname().machine != 'x86_64': cc = [os.environ.get('X86', '/usr/bin/FEX')] + cc
    return cc

def literals(line):
    """the string literals of a C line, outside comments: (start, end, text)"""
    code = line.split('/*')[0]
    return [(m.start(), m.end(), m[1].replace('\\n', '\n').replace('\\"', '"')) for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', code)]

def extract(lines):
    """assembly text of the file's __asm__ blocks and, for every line of it, the file's line"""
    text, owner, inside = [], [], False
    for i, l in enumerate(lines):
        if '__asm__(' in l: inside = True
        if not inside: continue
        for _, _, t in literals(l): text.append(t); owner += [i] * len(t)
        if re.search(r'"\s*\)\s*;', l.split('/*')[0]): inside = False
    text = ''.join(text); where, at = [], 0
    for part in text.split('\n'):
        where.append(owner[at] if at < len(owner) else (owner[-1] if owner else 0)); at += len(part) + 1
    return text, where

def refused(lines):
    asm, where = extract(lines)
    with tempfile.TemporaryDirectory() as d:
        s = os.path.join(d, 'a.s'); open(s, 'w').write(asm + '\n')
        r = subprocess.run(tools() + ['-mcpu=v73', '-mv73', '-mhvx=v73', '-mhmx', '-c', s, '-o', os.path.join(d, 'a.o'), '-ferror-limit=0'], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    bad, other = set(), []
    for m in re.finditer(r'a\.s:(\d+):\d+: error: (.*)', r.stderr):
        if 'resource use violation' in m[2]: bad.add(where[int(m[1]) - 1])
        else: other.append(m[0])
    if other: sys.exit('split73: the assembler refuses more than packets:\n' + '\n'.join(other[:10]))
    if r.returncode and not bad: sys.exit('split73: the assembler failed:\n' + r.stderr[-2000:])
    return bad

def regs(t):
    """registers named in t, pairs as both halves"""
    s = set()
    for m in re.finditer(r'\b([vr])(\d+):(\d+)\b', t): s |= {m[1] + m[2], m[1] + m[3]}
    t = re.sub(r'\b[vr]\d+:\d+\b', ' ', t)
    s |= set(re.findall(r'\b(?:v\d+|r\d+|q[0-3]|p[0-3]|m[01])\b', t))
    return s

class Ins:
    """one instruction: rd registers read, wr written (kill: unconditionally), new: read as .new, tmp: loaded as .tmp, mem: a memory access"""
    def __init__(self, t):
        self.t = t; self.new = set(re.findall(r'\b(v\d+|r\d+)\.new\b', t)); t = re.sub(r'\.new\b', '', t)
        self.mem = bool(re.search(r'\bv?mem[a-z]*\(', t)); inc = set(re.findall(r'\b(r\d+)\+\+', t)); self.tmp = set(); self.acc = False
        cond = t.lstrip().startswith('if')
        m = re.match(r'^\s*(?:if\s*\(([^)]*)\)\s*)?(.*?)\s*([|&^+-]?=)(?!=)\s*(.*)$', t)
        if not m: self.rd, self.wr = regs(t), inc
        else:
            lhs, op, rhs = m[2].strip(), m[3], m[4]; self.rd = regs(rhs) | (regs(m[1]) if m[1] else set()) | inc; self.wr = set(inc)
            if re.match(r'^v?mem', lhs): self.rd |= regs(lhs)
            elif lhs.endswith('.tmp'): self.tmp = regs(lhs[:-4]) # the loaded value is seen in this packet only, by those that name the register
            else:
                self.wr |= regs(re.sub(r'\.[a-z0-9]+$', '', lhs)); self.acc = op != '='
                if self.acc: self.rd |= self.wr
        self.kill = set() if cond else set(self.wr)

def parse(t):
    m = PACKET.match(t)
    return (m, [Ins(x.strip()) for x in m[2].split(';') if x.strip()]) if m else (None, None)

def dead_after(fn, at):
    """vector registers dead after packet fn[at] of a function: [(packet text, label)], by iterating liveness over its jumps and loops"""
    n = len(fn); succ = [[] for _ in range(n)]; loop = None
    def label(k, ref):
        num, way = ref[:-1], ref[-1]
        rng = range(k, -1, -1) if way == 'b' else range(k + 1, n)
        return next(j for j in rng if fn[j][1] == num)
    for k, (t, _) in enumerate(fn):
        m = re.search(r'loop0\((\d+[fb])', t)
        if m: loop = label(k, m[1])
        if 'jumpr r31' in t: continue
        j = re.search(r'\bjump(?::[tn]t)?\s+(\d+[fb])', t)
        if j: succ[k].append(label(k, j[1]))
        if ':endloop0' in t: succ[k].append(loop)
        if not (j and not re.search(r'\bif\s*\(', t)) and k + 1 < n: succ[k].append(k + 1)
    use, kill = [], []
    for t, _ in fn:
        _, ins = parse(t)
        if ins is None: use.append(set()); kill.append(set()); continue
        tmp = set().union(*(x.tmp for x in ins)) if ins else set()
        use.append({r for x in ins for r in x.rd if r[0] == 'v' and r not in tmp}); kill.append({r for x in ins for r in x.kill if r[0] == 'v'})
    live_in = [set() for _ in range(n)]; change = True
    while change:
        change = False
        for k in range(n - 1, -1, -1):
            out = set().union(*(live_in[s] for s in succ[k])) if succ[k] else set()
            new = use[k] | (out - kill[k])
            if new != live_in[k]: live_in[k] = new; change = True
    out = set().union(*(live_in[s] for s in succ[at])) if succ[at] else set()
    return {'v%d' % i for i in range(32)} - out

def split(t, dead=None):
    """one packet's text -> two packets, or None. dead(): registers dead after it, for a renamed X"""
    m, ins = parse(t)
    if not m or any(re.search(r'\b(jump|call|jumpr|loop[01]|allocframe|dealloc)\b', x.t) for x in ins): return None
    tmp = set().union(*(x.tmp for x in ins))
    pk = lambda xs, end='': '%s{ %s }%s%s' % (m[1], '; '.join(xs), end, m[4])
    cands = [i for pri in (0, 1) for i, x in enumerate(ins) if x.t.startswith('v') and not x.mem and not x.tmp and not (x.rd & tmp)
             and (re.search(r'\b(' + '|'.join(SHIFTY) + r')\b', x.t) is not None) == (pri == 0)]
    for i in cands:
        x = ins[i]
        go = [i] + [j for j in range(len(ins)) if j != i and ins[j].new & x.wr]; rest = [j for j in range(len(ins)) if j not in go]
        r_wr = set().union(*(ins[j].wr | ins[j].tmp for j in rest)) if rest else set()
        g_rd = set().union(*(ins[j].rd for j in go)); g_wr = set().union(*(ins[j].wr for j in go))
        if rest and not (g_rd & r_wr) and not (g_wr & r_wr) and not (any(ins[j].mem for j in go[1:]) and any(ins[j].mem for j in rest)):
            return pk([ins[j].t for j in rest]), pk([ins[j].t for j in go], m[3] or '')
    for i in cands:
        x = ins[i]; rest = [j for j in range(len(ins)) if j != i]
        if not any(ins[j].rd & x.wr or ins[j].wr & x.wr for j in rest):
            return pk([x.t]), pk([re.sub(r'\b(%s)\.new\b' % '|'.join(x.wr), r'\1', ins[j].t) if x.wr else ins[j].t for j in rest], m[3] or '')
    if dead is None: return None
    free = sorted(dead() - set().union(*(y.rd | y.wr | y.tmp for y in ins)), key=lambda r: int(r[1:]))
    for i in cands:
        x = ins[i]; rest = [j for j in range(len(ins)) if j != i]
        d = re.match(r'^(v\d+)(\.[a-z0-9]+)?\s*=(?!=)', x.t)
        if not free or not d or x.acc or len(x.wr) != 1 or len(rest) >= 4: continue
        r = free[0]
        return pk([r + x.t[len(d[1]):]]), pk([ins[j].t for j in rest] + ['%s=%s' % (d[1], r)], m[3] or '')
    return None

def functions(lines):
    """per file line of a packet: (the function's packets [(text, label)], its index)"""
    asm, where = extract(lines); fn, at, lab, cur = [], {}, None, []
    for k, l in enumerate(asm.split('\n')):
        s = l.strip()
        if s.startswith('.type'): cur = []; fn.append(cur)
        m = re.match(r'^(\d+):$', s)
        if m: lab = m[1]; continue
        if PACKET.match(s): at[where[k]] = (cur, len(cur)); cur.append((s, lab)); lab = None
    return at

def main():
    a = sys.argv[1:]
    lines = open(a[0]).read().split('\n')
    if '--check' in a: print(len(refused(lines))); return
    enc = lambda x: '"' + x.replace('"', '\\"').replace('\n', '\\n') + '"'
    for _ in range(4):
        bad = refused(lines)
        if not bad: break
        at = functions(lines)
        for i in sorted(bad, reverse=True):
            l = lines[i]; lit = literals(l)
            if len(lit) != 1: sys.exit('split73: line %d: not one packet: %s' % (i + 1, l))
            s, e, t = lit[0]; fn, k = at[i]
            two = split(t, lambda: dead_after(fn, k))
            if not two: sys.exit('split73: line %d: no instruction can leave this packet: %s' % (i + 1, t.strip()))
            ind = re.match(r'^\s*', l)[0]
            lines[i:i + 1] = [l[:s] + enc(two[0]) + l[e:].split('/*')[0].rstrip(), ind + enc(two[1]) + l[e:]]
    else:
        if refused(lines): sys.exit('split73: packets left after 4 rounds')
    hdr = '/* v73: made from %s by sim-test/chip/split73.py when the library is built: packets with two vector shifts split in two. Do not edit. */' % os.path.basename(a[0])
    open(a[1], 'w').write(hdr + '\n' + '\n'.join(lines))

if __name__ == '__main__': main()
