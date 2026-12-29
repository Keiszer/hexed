"""config_page.py HEXED [--write]: docs/config.md is made from the program's own table of settings; without --write it is compared."""
import json, os, subprocess, sys, tempfile
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../docs/config.md'); H = os.path.abspath(sys.argv[1]); S = {}
with tempfile.TemporaryDirectory() as d:
    for m in ('here', 'everywhere'):
        for x in json.loads(subprocess.run([H, 'config', 'list', m, '--json'], capture_output=True, text=True, check=True, env={'HOME': d}).stdout)['settings']: S.setdefault(x['name'], {**x, 'for': []})['for'].append(m)
    server = [l.split(None, 2) for l in subprocess.run([H, 'config', 'list'], capture_output=True, text=True, check=True, env={'HOME': d}).stdout.split('server limits\n')[1].splitlines()]
    names = subprocess.run([H, 'help'], capture_output=True, text=True, check=True, env={'HOME': d}).stdout.split('\n\n')[2]
o = '# Settings of hexed\n\nMade by cli/hexed/test/config_page.py from the program; change the table in cli/hexed/settings.cpp instead.\n\n## Commands\n\n```\n'+names+'\n```\n\n## Order\n\nThe first one that sets a value wins: flag, variable of your shell, what the [last start](#order) had, `env` in the config file, `models` entry, section of the command, `args`, what fits the model, built-in value.\n`hexed config show` tells where every value comes from.\n\n'
# by where a setting acts; a setting that is in no group stops this program
GROUPS = (
    ('Loading the model: what it takes in memory', 'Read once, when the model is loaded. A change needs a new start.', 'model table ctx-size cache-type-k cache-type-v compact sessions shared-memory ram-headroom threads'),
    ('Speed, power and the SSD', 'How the machine works while hexed runs.', 'ubatch-size two-stage power-mode load-power-mode ssd-awake'),
    ('Drafting', 'Faster writing by guessing ahead: [drafting.md](drafting.md).', 'model-draft draft-text draft-max'),
    ('Answers', 'What the model writes. A request to the server may give its own values.', 'predict temp top-p top-k min-p repeat-penalty repeat-last-n presence-penalty seed reasoning-effort chat-template-file chat-template-kwargs'),
    ('Server and network', 'How programs reach the model, and what is written down.', 'host port alias api-key api-key-file no-auth no-monitor log-file'),
    ('Only `hexed here`: Pi, its window and its sandbox', 'What the coding agent sees and can reach: [here.md](here.md).', 'tui network-access sandbox-access no-sandbox no-sidebar'),
    ('This start only', 'What is remembered of the last start: see Order above.', 'fresh'),
)
left = set(S)
for title, about, listed in GROUPS:
    o += f'## {title}\n\n{about}\n\n| Flag | In the config file | Default | Values | Meaning |\n|---|---|---|---|---|\n'
    for n in listed.split():
        x = S[n]; left.remove(n)
        v = ', '.join(x['choices']) if 'choices' in x else f"{x['low']:.0f} to {x['high']:.0f}" if x.get('high') and x['high'] >= 1 and x['low'] in (int(x['low']),) else f"{x['low']:g} to {x['high']:g}" if x.get('high') else ''
        o += f"| `{x['flags']}` | {'`'+x['name']+'`' if x['in_file'] else 'not allowed'} | {'' if x['default'] is None else '`'+json.dumps(x['default'])+'`'} | {v} | {x['help']}{'' if len(x['for']) == 2 else ' (only '+x['for'][0]+')'}{'; also the variable `'+x['variable']+'`' if x['variable'] else ''} |\n"
    o += '\n'
if left: sys.exit('FAIL config_page.py: in no group: ' + ' '.join(sorted(left)))
o += '## Limits of the server\n\nSection `server` of the config file.\n\n| Name | Default | Meaning |\n|---|---|---|\n'+''.join(f'| `{a}` | {float(b):g} | {c} |\n' for a, b, c in server)
if '--write' in sys.argv: open(P, 'w').write(o); print('written')
elif not os.path.exists(P) or open(P).read() != o: print('FAIL docs/config.md does not fit the program; run config_page.py HEXED --write'); sys.exit(1)
else: print('docs/config.md fits the program')
