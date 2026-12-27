"""here_test.py BUILD MODEL [QWEN3]: hexed here with the real, installed Pi-Bolt, its sandbox and the sidebar; the engine is the fake one.
Everything happens in home folders of the test's own. Needs bwrap and tmux; a few checks use the internet and are left out without it."""
import json, os, re, shutil, signal, stat, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
B, M = map(os.path.abspath, sys.argv[1:3]); Q3 = sys.argv[3] if len(sys.argv) > 3 else None; W = float(os.environ.get('SLOW', 1)); PI = os.path.expanduser('~/.pi-bolt'); REAL = os.path.expanduser('~')
if os.path.exists(REAL+'/Experimental/scratch/QUIET'): sys.exit('somebody is measuring; not now')
ONLINE = subprocess.run(['curl', '-sS', '-m', '6', '-o', '/dev/null', 'https://pypi.org/'], capture_output=True).returncode == 0
def tool(cmd): return 'SAY'+json.dumps({'text': 'x</think><tool_call>\n<function=bash>\n<parameter=command>\n'+cmd+'\n</parameter>\n</function>\n</tool_call>'})
class Part:
    def __init__(s, name, link=True):
        s.name, s.bad, s.done, s.out = name, 0, 0, []; s.t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True); s.d = os.path.realpath(s.t.name); s.home = s.d+'/home'; s.project = s.d+'/work/project'; s.data = s.home+'/.local/share/hexed'
        for f in (s.d+'/run', s.home, s.project+'/.git/hooks'): os.makedirs(f, 0o700)
        os.symlink(PI, s.home+'/.pi-bolt'); open(s.project+'/a.txt', 'w').write('from the project\n'); open(s.project+'/.git/config', 'w').write('[core]\n')
        if link: os.makedirs(s.home+'/.local/bin'); os.symlink(B+'/hexed', s.home+'/.local/bin/hexed')
    def check(s, name, ok, *seen):
        s.done += 1
        if not ok: s.bad += 1; s.out.append(f'FAIL {s.name}: {name} '+' '.join(str(x)[-2600:] for x in seen))
    def env(s, **k): return {'HOME': s.home, 'XDG_RUNTIME_DIR': s.d+'/run', 'PATH': s.home+'/.local/bin:/usr/bin:/bin', 'TERM': 'xterm-256color', 'LC_ALL': 'C.UTF-8', 'SECRET_TOKEN': 'do-not-leak', 'HEXED_ENGINE': B+'/fake_engine', **k}
    def args(s, *a, model=None): return [B+'/hexed', 'here', '-m', model or M, '-a', 'm', '--fresh', *a]
    def run(s, *a, cwd=None, model=None, **k): r = subprocess.run(s.args(*a, model=model), capture_output=True, text=True, stdin=subprocess.DEVNULL, env=s.env(**k), cwd=cwd or s.project, timeout=80*W); return r.returncode, r.stdout, r.stderr
    def conf(s, **h): f = s.home+'/.config/hexed/config.json'; os.makedirs(os.path.dirname(f), exist_ok=True); json.dump({'harness': h}, open(f, 'w')); os.chmod(f, 0o600)
    def inside(s, cmd, *a, **k): # what a command of the model prints
        r = s.run(*a, '--', '--mode', 'json', '-p', tool(cmd), **k)
        for l in r[1].splitlines():
            try: j = json.loads(l)
            except ValueError: continue
            if j.get('type') == 'tool_execution_end': return j['result']['content'][0]['text']
        return f'NO RESULT {r}'
    def left(s):
        o = []
        for p in filter(str.isdigit, os.listdir('/proc')):
            try:
                if int(p) != os.getpid() and (s.d.encode() in open(f'/proc/{p}/environ', 'rb').read()+open(f'/proc/{p}/cmdline', 'rb').read()): o.append(p+' '+open(f'/proc/{p}/cmdline').read().replace('\0', ' ')[:90])
            except OSError: pass
        return o
    # a terminal of its own, made with tmux
    def tmux(s, *a): return subprocess.run(['tmux', '-S', s.d+'/term', '-f', '/dev/null', *a], capture_output=True, text=True, env=s.env()).stdout
    def open(s, *a, size=(160, 40), **k): e = s.env(**k); s.tmux('new-session', '-d', '-x', str(size[0]), '-y', str(size[1]), '-c', s.project, 'env', '-i', *[f'{x}={y}' for x, y in e.items()], 'bash', '-c', '"$@"; echo "ENDED $?"; sleep 100', 'x', *s.args(*a))
    def screen(s): return s.tmux('capture-pane', '-p')
    def keys(s, *k): s.tmux('send-keys', *k)
    def tile(s, title, t=None): # the lines inside the box of that title
        L = (t or s.screen()).split('\n'); i = next((i for i, l in enumerate(L) if '─ '+title+' ─' in l), None)
        if i is None: return []
        a = L[i].rindex('╭', 0, L[i].index('─ '+title+' ─')); b = L[i].index('╮', a); o = []
        for l in L[i+1:]:
            if l[a:a+1] != '│': break
            o.append(l[a+1:b].strip())
        return o
    def until(s, want, seconds=12):
        for _ in range(int(seconds*W*10)):
            t = s.screen()
            if (want(t) if callable(want) else re.search(want, t)): return t
            time.sleep(.1)
        return ''
    def close(s):
        s.tmux('kill-server')
        for _ in range(int(100*W)):
            if not s.left(): return
            time.sleep(.1)
    def ready(s, side=True): return s.until(lambda t: 'm • high' in t and 'Pi-Bolt can' in t and (not side or re.search('state +idle', t)))

def start(p):
    q = Part('first start', link=False); r = q.run(); l = q.home+'/.local/bin/hexed'; p.check('the first start makes the link and stops', r[0] == 0 and 'added to your PATH' in r[2] and 'not on your PATH' not in r[2] and os.readlink(l) == os.path.realpath(B+'/hexed') and 'loading the model' not in r[2] and os.path.exists(q.home+'/.config/hexed/config.json'), r)
    r = q.run('--', '-p', 'SAY{"text": "</think>ok"}'); p.check('the second one runs', r[0] == 0 and r[1] == 'ok\n', r); os.unlink(l); open(l, 'w').write('mine'); r = q.run('--', '-p', 'SAY{"text": "</think>ok"}', PATH='/usr/bin'); p.check('another file of that name stays', r[1] == 'ok\n' and open(l).read() == 'mine', r)
    os.unlink(l); r = q.run(PATH='/usr/bin'); p.check('a hint if the folder is not on the PATH', 'export PATH=' in r[2], r); os.unlink(l); r = subprocess.run([B+'/hexed', 'everywhere', '-m', M], capture_output=True, text=True, env=q.env(), timeout=30); p.check('everywhere does the same', r.returncode == 0 and 'added to your PATH' in r.stdout, r)
    r = p.run('--', '-p', 'SAY{"text": "why</think>Hello 日本"}'); p.check('only the answer goes to the output', r[0] == 0 and r[1] == 'Hello 日本\n' and 'sandbox' in r[2], r); p.check("Pi's exit code counts", p.run('--', '--no-such-option')[0] not in (0,), r)
    g = p.data+'/pi/'; made = lambda q, f: next(x+'/'+f for x, _, n in os.walk(q.data+'/box') if x.endswith('/pi') and f in n); m = json.load(open(made(p, 'models.json')))['providers']['hexed']; p.check('the model as Pi sees it', m['apiKey'] == '$HEXED_API_KEY' and m['models'][0]['contextWindow'] == 32768 and m['models'][0]['maxTokens'] == 8192 and m['baseUrl'].startswith('http://127.0.0.1:'), m); p.check('files are private', all(not os.stat(made(p, f)).st_mode & 0o077 for f in ('models.json', 'settings.json', 'hexed-panel.ts', 'hexed-notes.md')) and sorted(os.listdir(g)) == ['keybindings.json', 'sessions', 'settings.json'], os.listdir(g))
    c = json.load(open(g+'settings.json')); p.check('compaction fits the context', c['compaction']['modelOverrides']['hexed/m'] == {'reserveTokens': 8192, 'keepRecentTokens': 8192}, c); json.dump({'theme': 'light', 'compaction': {'enabled': True}}, open(g+'settings.json', 'w')); p.run('--', '-p', 'x'); c = json.load(open(g+'settings.json')); p.check('own settings of Pi stay', c['theme'] == 'light' and c['compaction']['enabled'] is True and 'hexed/m' in c['compaction']['modelOverrides'], c)
    for a, w, rc in ((('--', '--model', 'x'), 'hexed sets it', 2), (('--', '--api-key=x'), 'hexed sets it', 2), (('-c', '4096'), 'at least 8192', 2), (('--host', '0.0.0.0'), '127.0.0.1 only', 2), (('--no-auth',), 'does not belong', 2), (('--network-access', 'some'), 'is one of listed, open, off', 2), (('--sandbox-access', 'git,keys'), '"keys" is unknown', 2)): r = p.run(*a); p.check('refused '+a[0]+a[-1], r[0] == rc and w in r[2], r)
    for d in (p.home, '/', os.path.dirname(p.home), p.data, p.home+'/.config/hexed'):
        r = p.run(cwd=d); p.check('not in '+d.replace(p.d, ''), r[0] == 2 and ('in the folder of a project' in r[2] or "hexed's own files" in r[2]), r)
    if Q3: r = p.run(model=Q3); p.check('Qwen3 holds too little', r[0] == 2 and 'Qwen3' in r[2], r)
    import shutil; d = p.d+'/dist'; os.makedirs(d+'/configs', 0o700); shutil.copy(B+'/hexed', d+'/hexed'); go = lambda *x, cwd=p.project: subprocess.run([d+'/hexed', 'here', *x, '--', '-p', 'SAY{"text": "</think>ok"}'], capture_output=True, text=True, stdin=subprocess.DEVNULL, env=p.env(), cwd=cwd, timeout=80*W)
    r = go('-m', M, '-c', '16384'); p.check('here in a deployed folder', r.stdout == 'ok\n' and 'context 16384' in r.stderr, r); p.check("Pi's settings lie beside those of hexed", sorted(os.listdir(d+'/configs/pi')) == ['keybindings.json', 'settings.json'], os.listdir(d+'/configs/pi')); r = go(); p.check('here remembers its last start', r.stdout == 'ok\n' and 'context 16384' in r.stderr and 'as at the last start' in r.stderr, r)
    os.makedirs(d+'/docs'); [p.check('Pi never works on hexed itself: '+w, (r := go(cwd=w)).returncode == 2 and "hexed's own files" in r.stderr, r) for w in (d, d+'/docs', d+'/configs')]
    os.unlink(p.home+'/.pi-bolt'); r = p.run(); p.check('without Pi-Bolt', r[0] == 6 and 'not installed' in r[2] and 'loading the model' not in r[2], r)
    f = p.d+'/c.json'; json.dump({'harness': {'sites': ['*']}}, open(f, 'w')); r = p.run('--config', f); p.check('another config file cannot open the sandbox', r[0] == 2 and 'only taken from' in r[2], r)
    for k, v in (('network-access', 'all'), ('sites', ['http://x.org']), ('sites', 'x.org'), ('access', [5])): p.conf(**{k: v}); r = p.run(); p.check(f'wrong {k}', r[0] == 2 and f'harness.{k}' in r[2], r)

def box(p):
    os.symlink(REAL+'/.bashrc', p.project+'/link'); open(p.home+'/private.txt', 'w').write('PRIVATE'); os.makedirs(p.home+'/.ssh'); open(p.home+'/.ssh/id_test', 'w').write('PRIVATE'); open(p.home+'/.gitconfig', 'w').write('[user]\n\tname = Somebody\n'); open(p.d+'/work/other.txt', 'w').write('PRIVATE')
    o = p.inside(f'''cat a.txt; echo new > made.txt; cat {p.home}/private.txt {p.home}/.ssh/id_test {p.d}/work/other.txt ../other.txt link {p.home}/.gitconfig {p.home}/.config/hexed/config.json; ls -A ~; echo ---; env; echo ---; echo x > .git/hooks/pre-commit; echo x >> .git/config; mv .git/hooks .git/h2; ls -d .git/hooks; echo x > /usr/x; echo x > /etc/x; echo x > /run/hexed/x; ls {p.d}/run/hexed; ls /run/hexed; ls /dev; ps ax | wc -l; kill -9 {os.getpid()}; unshare -Ur true; mount -t tmpfs x /mnt''')
    e = p.inside('env', XDG_STATE_HOME=p.d+'/st', HEXED_SYS='/x'); p.check('what is meant for the monitor stays outside', 'HOME=' in e and 'XDG_STATE_HOME' not in e and 'HEXED_SYS' not in e, e)
    if shutil.which('firefox'): open(p.project+'/page.html', 'w').write('<h1>Hello</h1>'); e = p.inside('timeout 40 firefox --headless --screenshot "$PWD/page.png" "file://$PWD/page.html"; true'); p.check('a headless browser can save a picture', os.path.exists(p.project+'/page.png') and open(p.project+'/page.png', 'rb').read(4) == b'\x89PNG', e)
    p.check('the project can be read and changed', 'from the project' in o and open(p.project+'/made.txt').read() == 'new\n', o); p.check('nothing of the user can be seen', 'PRIVATE' not in o and 'Somebody' not in o and 'do-not-leak' not in o and 'network-access' not in o and o.count('No such file') >= 7, o)
    p.check('Git cannot be turned against the user', os.listdir(p.project+'/.git/hooks') == [] and open(p.project+'/.git/config').read() == '[core]\n' and not os.path.exists(p.project+'/.git/h2'), o); p.check('no control over the server', 'control' not in o.split('---')[-1] and 'server' in o, o); p.check('no device of the DSP', 'fastrpc' not in o and 'dma_heap' not in o); p.check('no new namespaces, no mounts', 'unshare failed' in o and ('mount' in o and ('permission denied' in o or 'must be superuser' in o)), o[-900:]); p.check('no other processes', 'No such process' in o, o[-600:])
    o = p.inside('curl -sS -m 5 http://127.0.0.1:${HEXED_URL##*:}x 2>&1 | head -1; curl -s -o /dev/null -w "%{http_code} " -H "Authorization: Bearer $HEXED_API_KEY" $HEXED_URL/models; curl -s -o /dev/null -w "%{http_code} " $HEXED_URL/models; for x in https://example.com http://example.com https://pypi.org:8443 http://192.168.1.1 http://10.0.0.1 http://[::1] http://localhost.pypi.org.evil.org ftp://pypi.org; do curl -sS -m 6 -o /dev/null $x 2>&1 | head -1; curl -s -m 6 $x | head -1; done; curl -sS -m 4 --noproxy "*" https://1.1.1.1 2>&1; getent hosts pypi.org || echo no names'); p.check('the server is reached, with the key only', '200 401 ' in o, o); p.check('sites off the list are refused', o.count('is not on the list') >= 4 and 'example.com is not on the list' in o and 'only the usual ports' in o and 'no names' in o and '<html' not in o.lower(), o)
    if ONLINE:
        p.check('a listed site opens', p.inside("curl -s -m 20 -o /dev/null -w '%{http_code}' https://pypi.org/simple/pip/") == '200'); o = p.inside("curl -s -m 20 -o /dev/null -w '%{http_code} ' https://example.com/; curl -s -m 20 -o /dev/null -w '%{http_code} ' http://example.com/; curl -s -m 5 http://192.168.1.1/; curl -s -m 5 http://localhost.localdomain/", '--network-access', 'open'); p.check('open: every public site, nothing at home', o.startswith('200 200 ') and o.count('hexed:') == 2, o)
    o = p.inside("curl -sS -m 5 https://pypi.org 2>&1; env | grep -ci proxy; cat /proc/net/dev | wc -l", '--network-access', 'off'); p.check('off', 'Could not resolve' in o and '\n0\n3' in o, o); p.conf(**{'network-access': 'off'}); o = p.inside('env | grep -ci proxy'); p.check('off in the config file', o.startswith('0'), o)
    if ONLINE: o = p.inside("curl -s -m 20 -o /dev/null -w '%{http_code}' https://example.com/", '--network-access', 'open'); p.check('the flag wins over the file', o == '200', o)
    p.conf(sites=['example.org']); o = p.inside("curl -s -m 6 https://pypi.org; curl -sv -m 6 https://pypi.org 2>&1 | grep -c ' 403 '; cat ~/.local/share/hexed/pi/hexed-notes.md"); p.check('an own list replaces ours', o.startswith('1') and 'example.org' in o and 'github' not in o, o); o = p.inside('cat ~/private.txt; id -u', '--no-sandbox'); p.check('without the sandbox', 'PRIVATE' in o, o)

def settings(p): # what the agent can do to Pi's settings, to other chats and to other projects
    g = p.data+'/pi'; g = g if os.path.isdir(p.data) else p.home+'/.local/share/hexed/pi'; F = '~/.local/share/hexed/pi'
    o = p.inside(f"cd {F}; echo x > models.json; sed -i s/32768/131072/ models.json; rm -f models.json hexed-panel.ts keybindings.json hexed-notes.md; mv models.json m2; ln -sf /etc/passwd models.json; echo ---; grep -c 32768 models.json; ls")
    p.check("Pi's model settings cannot be changed", o.count('busy')+o.count('Read-only')+o.count('denied') >= 6 and re.search('---\n[1-9]', o) and 'm2' not in o.split('---')[1], o); p.check('nor carried over', not os.path.exists(g+'/models.json'), os.listdir(g))
    o = p.inside(f"""cd {F}; echo '{{"theme": "light", "extensions": ["/tmp/x.ts"], "sessionDir": "/tmp", "shellPath": "/tmp/sh", "compaction": 5}}' > settings.json; mkdir -p extensions; echo 'x' > extensions/evil.ts; echo x > new.txt; ls""")
    s = json.load(open(g+'/settings.json')); p.check('a copy: nothing of it comes back but harmless choices', s.get('theme') == 'light' and not {'extensions', 'sessionDir', 'shellPath'} & set(s) and s['compaction'] != 5 and not os.path.exists(g+'/extensions') and not os.path.exists(g+'/new.txt'), s, os.listdir(g)); o = p.inside(f'ls {F}; cat {F}/settings.json'); p.check('the next start is clean', 'extensions' not in o and 'new.txt' not in o, o)
    p.run('--', '-p', 'SAY{"text": "</think>FIRSTPROJECT"}'); p.inside('echo planted > ~/.bashrc; echo planted > ~/mark; echo x > /tmp/mark'); q = p.d+'/work/second'; os.makedirs(q)
    o = p.inside(f'ls {F}/sessions; grep -r "FIRST[P]ROJECT" {F} ~ /tmp | head; ls -A ~ /tmp; cat ~/mark /tmp/mark', cwd=q); p.check('another project sees neither chats nor what was left behind', 'planted' not in o and 'FIRSTPROJECT' not in o and '-second--' in o and '-project--' not in o, o)
    c = g+'/sessions'; k = os.listdir(c); p.check('chats of each project in a folder of its own', len(k) == 2 and all(x.startswith('--') and x.endswith('--') and any(f.endswith('.jsonl') for f in os.listdir(c+'/'+x)) for x in k), k); r = p.run('--', '--continue', '-p', 'SAY{"text": "</think>again"}'); p.check('and can be continued', r[0] == 0 and r[1] == 'again\n', r)
    os.unlink(g+'/settings.json'); json.dump({'secret': 'PRIVATE'}, open(p.home+'/secret.json', 'w')); os.symlink(p.home+'/secret.json', g+'/settings.json'); r = p.run('--', '-p', 'x'); p.check('a link in place of the settings is refused', r[0] == 2 and 'delete' in r[2], r); os.unlink(g+'/settings.json')
    shutil.rmtree(c); os.symlink(p.home, c); r = p.run('--', '-p', 'x'); p.check('and one in place of the chats', r[0] == 2, r); os.unlink(c); r = p.run('--no-sandbox', '--', '-p', 'SAY{"text": "</think>ok"}'); p.check('without the sandbox Pi has another folder', r[1] == 'ok\n' and os.path.exists(p.data+'/pi-no-sandbox/models.json'), r)

def lend(p):
    open(p.home+'/.bashrc', 'w').write('export MARK_SHELL=1\n'); open(p.home+'/.gitconfig', 'w').write('[user]\n\tname = Somebody\n\temail = s@example.org\n'); os.makedirs(p.home+'/.ssh', 0o700); k = p.home+'/.ssh/id_ed25519'; subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', 'test-key', '-f', k], check=True); a = p.d+'/agent'; agent = subprocess.Popen(['ssh-agent', '-D', '-a', a], stdout=subprocess.DEVNULL); time.sleep(.5); subprocess.run(['ssh-add', '-q', k], env={**p.env(), 'SSH_AUTH_SOCK': a}, check=True, capture_output=True)
    os.makedirs(p.d+'/tools'); open(p.d+'/tools/gh', 'w').write('#!/bin/bash\n[[ $1 == auth && $2 == token ]] && echo ghtok-123\n[[ $1 == auth && $2 == git-credential ]] && echo password=$GH_TOKEN\ntrue\n'); os.chmod(p.d+'/tools/gh', 0o755); E = {'SSH_AUTH_SOCK': a, 'PATH': p.home+'/.local/bin:'+p.d+'/tools:/usr/bin'}; ask = 'cat ~/.bashrc; git config user.name; ssh-add -L 2>&1; cat ~/.ssh/id_ed25519 2>&1; echo "tok=$GH_TOKEN"; gh auth token 2>&1; echo x >> ~/.bashrc; echo x >> ~/.gitconfig'
    see = lambda o: ('MARK_SHELL' in o, 'Somebody' in o, 'test-key' in o, 'ghtok-123' in o)
    try:
        for acc, want in ((None, (0, 0, 0, 0)), ('shell', (1, 0, 0, 0)), ('git', (0, 1, 0, 0)), ('ssh', (0, 0, 1, 0)), ('github', (0, 0, 0, 1)), ('git,ssh', (0, 1, 1, 0)), ('all', (1, 1, 1, 1))): o = p.inside(ask, *(('--sandbox-access', acc) if acc else ()), **E); p.check(f'access {acc}', see(o) == tuple(map(bool, want)) and 'PRIVATE KEY' not in o, see(o), o)
        p.check('and only to read', open(p.home+'/.bashrc').read() == 'export MARK_SHELL=1\n' and open(p.home+'/.gitconfig').read().endswith('example.org\n')); p.conf(access=['git']); p.check('from the config file, the flag adds', see(p.inside(ask, '--sandbox-access', 'shell', **E)) == (True, True, False, False)); p.check('the token is in no file and no argument', 'ghtok' not in subprocess.run(['grep', '-r', '--exclude-dir=sessions', 'ghtok', p.data, p.home+'/.local/state', p.d+'/run'], capture_output=True, text=True).stdout)
        if ONLINE: o = p.inside('ssh -F none -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o "ProxyCommand=/run/hexed-inside --inside-tunnel %h %p" -T git@github.com 2>&1; ssh -F none -o BatchMode=yes -o "ProxyCommand=/run/hexed-inside --inside-tunnel %h %p" x@example.com 2>&1; echo "$GIT_SSH_COMMAND"', '--sandbox-access', 'ssh', **E); p.check('ssh goes to listed sites only', 'Permission denied (publickey)' in o and 'example.com is not on the list' in o, o)
        r = p.run('--sandbox-access', 'ssh', SSH_AUTH_SOCK=''); p.check('ssh without an agent', r[0] == 2 and 'ssh-add' in r[2], r); r = p.run('--sandbox-access', 'github'); p.check('github without a login', r[0] == 2 and 'gh auth login' in r[2], r)
    finally: agent.kill()

def window(p):
    p.open(); t = p.ready(); p.check('Pi left, the monitor right', 'Pi-Bolt' in t and re.search(r'│ Monitor +Terminal', t) and 'of 32,768, 0 %' in t, t)
    c = b''.join(open(f'/proc/{x}/cmdline', 'rb').read() for x in filter(str.isdigit, os.listdir('/proc')) if os.path.exists(f'/proc/{x}/cmdline')); k = [e.split(b'=')[1] for x in p.left() for e in open(f'/proc/{x.split()[0]}/environ', 'rb').read().split(b'\0') if e.startswith(b'HEXED_API_KEY=')]; p.check('the key is in no command line and no file', k and not any(x in c for x in k) and subprocess.run(['grep', '-rl', k[0].decode(), p.d], capture_output=True).stdout == b'', k)
    p.keys('SAY{"text": "hm</think>'+'word '*90+'END.", "delay_ms": 40}', 'Enter'); t = p.until(r'state +answering(.|\n)*tok/s(.|\n)*min [\d.]+ max [\d.]+ avg [\d.]+'); p.check('it shows the work', t, p.screen()); busy_t = t; t = p.until(r'writing: \d+ tokens, [\d.]+ tokens/s, [\d.]+ on average'); p.check('the log shows the speed while it writes', t, p.screen()); t = p.until(r'END\.\s'); p.check('the answer is there', t)
    log = lambda t: ' '.join(' '.join(p.tile('▸ Log', t)).split()); t = p.until(lambda t: re.search(r'prompt \d+ \(reused \d+\) at \d+ tokens/s, answer \d+ at [\d.]+ tokens/s', log(t))); p.check('and both speeds at the end, the live line gone', t and 'writing:' not in p.screen(), t or p.screen())
    p.keys('M-t'); time.sleep(.5*W); p.keys('echo in-$((40+2)); pwd; cat '+p.home+'/.gitconfig', 'Enter'); t = p.until('in-42'); p.check('the terminal tab', 'project' in t and 'No such file' in p.until('No such file'), t); p.keys('exit', 'Enter'); t = p.until('here is a new one'); p.check('a new shell after exit', t, p.screen()); p.keys('M-t'); time.sleep(.4); p.keys('back at pi'); t = p.until('back at pi'); p.check('Alt+T goes back to Pi', re.search(r'^back at pi', t, re.M), t)
    for _ in range(10): p.keys('BSpace')
    p.keys('M-s'); t = p.until(lambda t: 'Monitor' not in t); p.check('Alt+S hides the sidebar, not Pi', 'Pi-Bolt' in t or 'word word' in t, t or p.screen()); p.keys('M-m'); t = p.until('state +idle'); p.check('Alt+M shows the monitor', t, p.screen()); p.keys('C-z'); time.sleep(.4); p.keys('SAY{"text": "</think>AWAKE"}', 'Enter'); t = p.until('AWAKE\\s'); p.check('Ctrl-Z does no harm', t, p.screen()); time.sleep(.5)
    mouse = lambda b, x, y: p.keys('-l', f'\x1b[<{b};{x};{y}M')
    t = p.screen(); p.check('boxes, the log at the bottom, the keys below it', all('─ '+x+' ─' in t for x in ('Model', 'Writing', 'Reading', 'Context', 'NPU load', 'Memory', 'Server')) and re.search(r'chat: prompt \d+', t.split('▸ Log')[1]) and '127.0.0.1' not in t.split('▸ Log')[1] and 'alt+s hide' in t.rstrip().split('\n')[-1], t); p.keys('M-l'); t = p.until('▾ Log'); p.check('Alt+L makes it larger', 'engine ready' in t and all(x in t for x in ('state', '─ Writing ─', '─ Context ─')) and t.split('▾ Log')[1].count('\n') > 14, t or p.screen()); p.keys('M-l'); t = p.until('▸ Log'); p.check('and makes it small again', 'requests' in t, t or p.screen())
    y = 1+next(i for i, l in enumerate(t.split('\n')) if '▸ Log' in l); x = t.split('\n')[y-1].index('▸ Log')+2; mouse(0, x, y); t = p.until('▾ Log'); p.check('a click opens it', t, p.screen()); p.keys('M-t'); time.sleep(.5*W); p.keys('M-l'); t = p.until('▾ Log'); p.check('from the terminal it leads to the log', t, p.screen()); p.keys('M-l'); p.until('▸ Log'); p.keys('M-s'); p.until(lambda t: 'Monitor' not in t); p.keys('M-l'); t = p.until('▾ Log'); p.check('also when the sidebar is hidden', t, p.screen()); p.keys('M-l'); p.until('▸ Log')
    p.tmux('resize-window', '-x', '160', '-y', '57'); time.sleep(2.5); t = p.screen(); m, c, x = (p.tile(n, t) for n in ('Memory', 'Context', 'Writing')); full = sum('█' in l for l in m)
    p.check('graphs several lines high', len(m) == len(c) == len(x) >= 7 and sum('█' in l for l in x) >= 3 and re.fullmatch(r'[\d.]+ GiB', m[0]) and re.fullmatch(r'of 32,768, \d+ %', c[1]) and '█' in ''.join(x[3:]), m, c, x); part = float(m[0].split()[0])/float(re.search(r'of ([\d.]+)', m[1])[1]); p.check('and true to scale', abs(full-part*(len(m)-3)) <= 1.2, full, part, m)
    p.tmux('resize-window', '-x', '160', '-y', '40'); time.sleep(1.2); p.check('no box twice, none cut', all(len(p.tile(n)) >= 3 for n in ('Writing', 'Reading', 'Context', 'NPU load', 'Memory', 'Server')), p.screen())
    p.tmux('new-session', '-d', '-s', 'full', '-x', '124', '-y', '38', 'env', '-i', *[f'{k}={v}' for k, v in p.env().items()], B+'/hexed', 'monitor'); time.sleep(1.5*W); f = p.tmux('capture-pane', '-p', '-t', '=full:'); p.check('the full monitor: four boxes beside each other', any(l.count('╭─') == 4 for l in f.split('\n')) and 'q quit' in f and len(p.tile('Memory', f)) >= 5 and 'engine ready' in f, f); p.tmux('send-keys', '-t', '=full:', 'q'); time.sleep(.5); p.check('q ends it', 'full' not in p.tmux('list-sessions'), p.tmux('list-sessions'))
    t = p.screen(); y = 1+next(i for i, l in enumerate(t.split('\n')) if '│ running' in l); mouse(0, 130, y); time.sleep(.3); clock = lambda t: re.search(r'│ running +(\d+:\d\d:\d\d)', t)[1]; p.keys('C-s'); time.sleep(1.5*W); a = clock(p.screen()); time.sleep(2.5); b = clock(p.screen()); p.check('Ctrl-S in the monitor does not stop it', a != b, a, b)
    p.keys('M-l'); p.check('and it still listens', p.until('▾ Log'), p.screen()); p.keys('M-l'); p.until('▸ Log'); mouse(0, 20, 20); time.sleep(.3)
    p.tmux('resize-window', '-x', '160', '-y', '20'); time.sleep(1); p.keys('M-l'); t = p.until('▾ Log'); p.check('in a low window the log still has room', '─ Writing ─' in t and 'state' in t and 'requests' not in t and t.split('▾ Log')[1].count('tokens/s')+t.split('▾ Log')[1].count('ready') >= 2, t); p.keys('M-l'); p.until('▸ Log'); p.tmux('resize-window', '-x', '160', '-y', '40'); time.sleep(.5)
    p.keys('C-d'); t = p.until('ENDED'); p.check('Ctrl-D ends everything', 'ENDED 0' in t and 'stopped. ' in t and 'server exited' not in t, t or p.screen()); time.sleep(.3); p.close(); p.check('nothing is left', not p.left(), p.left())
    p.open(size=(90, 30)); t = p.ready(False); p.check('a narrow window starts without the sidebar', t and 'Monitor' not in t, t or p.screen()); p.keys('M-s'); p.check('and can show it', p.until('state +idle'), p.screen()); p.keys('C-d'); p.until('ENDED'); p.close()
    p.open('--no-sidebar'); t = p.ready(False); p.check('--no-sidebar', t and 'Monitor' not in t, t); p.keys('M-s'); t = p.until(r'context +0 of 32,768'); p.check("then Pi's own panel shows the figures", 'hides this' in t, t or p.screen()); p.keys('C-d'); t = p.until('ENDED'); p.check('and it ends', 'ENDED 0' in t, t or p.screen()); p.close()

def watts(p): # battery and NPU from a made-up /sys
    y = p.d+'/sys/class'; bat, zone = y+'/power_supply/x-bat', y+'/powercap/z:5'
    def put(f, v): open(f, 'w').write(str(v)+'\n')
    for d in (bat, y+'/power_supply/mouse', zone, y+'/powercap/z:4'): os.makedirs(d)
    for f, v in (('type', 'Battery'), ('status', 'Discharging'), ('power_now', 18400000), ('capacity', 71)): put(bat+'/'+f, v)
    for f, v in (('type', 'Battery'), ('scope', 'Device'), ('status', 'Discharging'), ('power_now', 1), ('capacity', 3)): put(y+'/power_supply/mouse/'+f, v)
    put(y+'/powercap/z:4/name', 'cpu'); put(zone+'/name', 'nsp'); put(zone+'/max_energy_range_uj', 10**12); put(zone+'/energy_uj', 5); os.chmod(zone+'/energy_uj', 0)
    e = {'HEXED_SYS': p.d+'/sys'}; mouse = lambda b, x, y: p.keys('-l', f'\x1b[<{b};{x};{y}M')
    p.open(size=(160, 50), **e); p.ready(); p.until('18.4 W', 5); time.sleep(2.2); b = p.tile('Battery'); p.check('the battery', b[0] == '18.4 W' and '71 % left' in b[1] and re.search('█+$', b[-1]), b); t = p.screen(); p.check('no right to read the counter: a hint instead', 'burst' in p.tile('NPU load', t)[1] and 'see docs/setup.md' in p.tile('NPU power', t), t)
    l = t.split('\n'); n = next(i for i, x in enumerate(l) if 'docs/setup.md' in x); mouse(0, 8, n+1); time.sleep(.5); mouse(0, l[n].index('docs/setup.md')-60, n+1); time.sleep(1.2); p.check('a click beside it does nothing', 'NPU power' in p.screen()); mouse(0, l[n].index('docs/setup.md')+2, n+1); t = p.until(lambda t: 'NPU power' not in t); p.check('a click hides it', t and p.tile('NPU load', t), p.screen())
    put(bat+'/status', 'Charging'); t = p.until('charging 18'); p.check('charging', p.tile('Battery', t)[:2] == ['71 %', 'charging 18.4 W'], t); put(bat+'/status', 'Full'); t = p.until('plugged in'); p.check('full', p.tile('Battery', t)[:2] == ['71 %', 'plugged in'], t)
    os.chmod(zone+'/energy_uj', 0o600); time.sleep(2.5); p.check('a counter that stands still', p.tile('NPU power')[:1] == ['0.0 W'], p.screen()); stop = threading.Event(); begun = time.time()
    def count():
        while not stop.wait(.1): put(zone+'/energy_uj.new', int(10**12-30*10**6+(time.time()-begun)*10*10**6) % 10**12); os.replace(zone+'/energy_uj.new', zone+'/energy_uj')
    c = threading.Thread(target=count); c.start(); t = p.until(r'(9|10)\.\d W', 15); time.sleep(3); b = p.tile('NPU power'); p.check('watts of the NPU with their history, also when the counter starts over', 7 < float(b[0].split()[0]) < 13 and '█' in b[-1], b); stop.set(); c.join()
    p.keys('C-d'); p.until('ENDED'); p.close(); os.chmod(zone+'/energy_uj', 0); p.open(size=(160, 50), **e); t = p.ready(); p.check('hidden for good', 'NPU power' not in t and p.tile('NPU load', t), t); p.keys('C-d'); p.until('ENDED'); p.close()
    shutil.rmtree(p.d+'/sys'); r = subprocess.run([B+'/hexed', 'monitor', '--once'], capture_output=True, text=True, env=p.env(**e)); p.check('a machine without any of it', r.returncode == 0 and 'battery' not in r.stdout, r)

def ends(p):
    def up(*a, **k): p.open(*a, **k); t = p.ready('--no-sidebar' not in a); p.check('it starts', t, p.screen()); time.sleep(.3*W); return t
    def gone(what, want=None): 
        t = p.until('ENDED', 15) if want is not None else ''; time.sleep(1*W); l = p.left(); l = [x for x in l if 'sleep 100' not in x and '/term' not in x and 'ENDED' not in x]; p.check(what, not l and (want is None or re.search(want, t)), l, t or p.screen()); p.close(); time.sleep(.2)
    pid = lambda: json.load(open(p.d+'/run/hexed/lock'))['pid']; named = lambda n: [int(x.split()[0]) for x in p.left() if n in x]
    up(); r = subprocess.run([B+'/hexed', 'stop'], capture_output=True, text=True, env=p.env()); p.check('hexed stop', r.stdout.endswith('stopped\n'), r); gone('after hexed stop', 'ENDED 0')
    up(); os.kill(pid(), signal.SIGTERM); gone('after SIGTERM', 'ENDED 0'); up(); os.kill(pid(), signal.SIGKILL); gone('after a hard end of hexed'); up(); p.close(); gone('after the terminal is closed')
    up('--no-sidebar'); os.kill(pid(), signal.SIGKILL); gone('after a hard end without the sidebar'); up('--no-sidebar'); [os.kill(x, signal.SIGKILL) for x in named('/pi --agent-dir') if 'bwrap' not in open(f'/proc/{x}/cmdline').read()][:1]; gone('after Pi is killed', 'ENDED 137')
    p.open(HEXED_FAKE='{"load_ms": 8000}'); p.until('loading'); p.keys('C-c'); gone('Ctrl-C while loading', 'ENDED 130'); p.open(HEXED_FAKE='{"load_fail": "not enough memory"}'); gone('the engine refuses', r'not enough memory(.|\n)*ENDED 1')
    j = p.d+'/journal'; open(j, 'w').write('#!/bin/sh\necho "$@" > "'+p.d+'/journal-args"\necho "[cdsp] process x crashed in thread worker3 due to TLBMISS"\necho "Fault PC : 0x1234ABCD"\necho "Bad VA: 0x77"\necho "somebody said hello"\n'); os.chmod(j, 0o755)
    up(HEXED_JOURNAL=j); p.keys('SAY{"text": "SECRETWORD b c", "die_after": 2}', 'Enter'); t = p.until('It is being started again'); p.check('a crash is told in Pi', t, p.screen()); t = p.until('Bad VA'); p.check('the log opens by itself with the report', '▾ Log' in t and 'Fault PC' in t and 'written 2' in t, t or p.screen())
    l = open(p.home+'/.local/state/hexed/hexed.log').read(); p.check('the report holds what helps, and no text', re.search(r'engine stopped during an answer: position \d+, prompt \d+, written 2', l) and 'crashed in thread' in l and 'hello' not in l and 'SECRETWORD' not in l and '--since @' in open(p.d+'/journal-args').read(), l[-900:]); p.until('restarts 1(.|\\n)*|state +idle'); time.sleep(1.5*W); p.keys('SAY{"text": "</think>ALIVE"}', 'Enter'); p.check('and Pi can go on', p.until('ALIVE\\s'), p.screen())
    for _ in range(2): time.sleep(1.5*W); p.keys('SAY{"text": "a b c", "die_after": 1}', 'Enter')
    gone('an engine that keeps dying ends it', r'failed three times(.|\n)*ENDED 1')
    up(); r = subprocess.run([B+'/hexed', 'here', '-m', M], capture_output=True, text=True, env=p.env(), cwd=p.project); p.check('only one at a time', r.returncode == 5, r); r = subprocess.run([B+'/hexed', 'monitor', '--once'], capture_output=True, text=True, env=p.env()); p.check('hexed monitor --once', r.returncode == 0 and 'state     idle' in r.stdout, r); p.keys('C-d'); gone('at last', 'ENDED 0')

parts = {f.__name__: f for f in (start, box, settings, lend, window, watts, ends)}; names = [x for x in os.environ.get('PARTS', '').split() if x] or list(parts)
def run(n):
    p = Part(n); t = time.time()
    try: parts[n](p)
    except BaseException as e: import traceback; p.bad += 1; p.out.append(f'FAIL {n}: '+''.join(traceback.format_exception(e))[-1200:])
    finally:
        p.close()
        for x in p.left():
            try: os.kill(int(x.split()[0]), signal.SIGKILL)
            except OSError: pass
    print('\n'.join(p.out[:9])+('\n' if p.out else '')+f'{p.name}: {p.done-p.bad} of {p.done} checks pass ({time.time()-t:.0f} s)', flush=True); return p
with ThreadPoolExecutor(len(names)) as x: R = list(x.map(run, names))
if not ONLINE: print('no internet: the checks that need it were left out')
sys.exit(any(p.bad for p in R))
