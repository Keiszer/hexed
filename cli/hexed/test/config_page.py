"""config_page.py HEXED [--write]: docs/config.md is made from the program's own table of settings; without --write it is compared."""
import json, os, subprocess, sys, tempfile
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../docs/config.md'); H = os.path.abspath(sys.argv[1]); S = {}
with tempfile.TemporaryDirectory() as d:
    for m in ('here', 'everywhere'):
        for x in json.loads(subprocess.run([H, 'config', 'list', m, '--json'], capture_output=True, text=True, check=True, env={'HOME': d}).stdout)['settings']: S.setdefault(x['name'], {**x, 'for': []})['for'].append(m)
    server = [l.split(None, 2) for l in subprocess.run([H, 'config', 'list'], capture_output=True, text=True, check=True, env={'HOME': d}).stdout.split('server limits\n')[1].splitlines()]
    names = subprocess.run([H, 'help'], capture_output=True, text=True, check=True, env={'HOME': d}).stdout.split('\n\n')[2]
o = '# Settings of hexed\n\nMade by cli/hexed/test/config_page.py from the program; change the table in cli/hexed/settings.cpp instead.\n\n## Commands\n\n```\n'+names+'\n```\n\n## Order\n\nThe first one that sets a value wins: flag, variable of your shell, `env` in the config file, `models` entry, section of the command, `args`, what fits the model, built-in value.\n`hexed config show` tells where every value comes from.\n\n## Settings\n\n| Flag | In the config file | Default | Values | Meaning |\n|---|---|---|---|---|\n'
for x in S.values():
    v = ', '.join(x['choices']) if 'choices' in x else f"{x['low']:.0f} to {x['high']:.0f}" if x.get('high') and x['high'] >= 1 and x['low'] in (int(x['low']),) else f"{x['low']:g} to {x['high']:g}" if x.get('high') else ''
    o += f"| `{x['flags']}` | {'`'+x['name']+'`' if x['in_file'] else 'not allowed'} | {'' if x['default'] is None else '`'+json.dumps(x['default'])+'`'} | {v} | {x['help']}{'' if len(x['for']) == 2 else ' (only '+x['for'][0]+')'}{'; also the variable `'+x['variable']+'`' if x['variable'] else ''} |\n"
o += '\n## Limits of the server\n\nSection `server` of the config file.\n\n| Name | Default | Meaning |\n|---|---|---|\n'+''.join(f'| `{a}` | {float(b):g} | {c} |\n' for a, b, c in server)
if '--write' in sys.argv: open(P, 'w').write(o); print('written')
elif not os.path.exists(P) or open(P).read() != o: print('FAIL docs/config.md does not fit the program; run config_page.py HEXED --write'); sys.exit(1)
else: print('docs/config.md fits the program')
