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
    ('Loading the model: what it takes in memory', 'Read once, when the model is loaded. A change needs a new start.', 'model table ctx-size cache-type-k cache-type-v cache-rotation compact sessions shared-memory ram-headroom expert-ram threads'),
    ('Speed, power and the SSD', 'How the machine works while hexed runs.', 'ubatch-size two-stage power-mode load-power-mode ssd-awake'),
    ('Drafting', 'Faster writing by guessing ahead: [drafting.md](drafting.md).', 'model-draft draft-text draft-max'),
    ('Answers', 'What the model writes. A request to the server may give its own values.', 'predict temp top-p top-k min-p repeat-penalty repeat-last-n presence-penalty seed reasoning-effort chat-template-file chat-template-kwargs'),
    ('Server and network', 'How programs reach the model, and what is written down.', 'host port alias api-key api-key-file no-auth no-monitor log-file'),
    ('Only `hexed here`: Pi, its window and its sandbox', 'What the coding agent sees and can reach: [here.md](here.md).', 'tui network-access sandbox-access no-sandbox no-sidebar'),
    ('This start only', 'What is remembered of the last start: see Order above.', 'fresh'),
)
# what a table cannot say, after the table of its group
NOTES = {'Loading the model: what it takes in memory': """**Models other than Quasar** ignore `model-draft`, `draft-text`, `two-stage`, `compact`, `table`, `load-power-mode`,
`threads` and `ssd-awake`, and take at most 8192 for `ubatch-size`.

**Which cache format.** The cache grows with the context, not with the text: `ctx-size` tokens are set aside at the start. `q8_0` is the default of every model. `f16` is not rounded: it is there for reference, to see what another format costs a model, and Quasar does not have it. Against `f16`, `q8_0` takes 53 % of the memory, `q5_0` 34 % and `q4_0` 28 %; reading and writing are a little slower with all three.

- `q8_0`: close to `f16` in every model tried here, as close as llama.cpp's own `q8_0`. The models with experts from LFM2.5 differ most: they choose another word now and then, but rate a given text the same.
- `q5_0`: fine for Quasar, LFM, Llama 3.2 and Gemma 4; Qwen3 loses a little.
- `q4_0`: fine for Quasar, usable for LFM and Llama 3.2; Gemma 4 loses a little, Qwen3 clearly.
- Qwen2.5-0.5B is not usable with either of the last two.

These come from short comparisons with `f16` on a few texts, so try your own texts before you rely on a small format.
""",
         'Drafting': "Drafting works with Quasar only.\n"}
left = set(S)
for title, about, listed in GROUPS:
    o += f'## {title}\n\n{about}\n\n| Flag | In the config file | Default | Values | Meaning |\n|---|---|---|---|---|\n'
    for n in listed.split():
        x = S[n]; left.remove(n)
        v = ', '.join(x['choices']) if 'choices' in x else f"{x['low']:.0f} to {x['high']:.0f}" if x.get('high') and x['high'] >= 1 and x['low'] in (int(x['low']),) else f"{x['low']:g} to {x['high']:g}" if x.get('high') else ''
        o += f"| `{x['flags']}` | {'`'+x['name']+'`' if x['in_file'] else 'not allowed'} | {'' if x['default'] is None else '`'+json.dumps(x['default'])+'`'} | {v} | {x['help']}{'' if len(x['for']) == 2 else ' (only '+x['for'][0]+')'}{'; also the variable `'+x['variable']+'`' if x['variable'] else ''} |\n"
    o += '\n' + (NOTES[title] + '\n' if title in NOTES else '')
if left: sys.exit('FAIL config_page.py: in no group: ' + ' '.join(sorted(left)))
o += '## Limits of the server\n\nSection `server` of the config file.\n\n| Name | Default | Meaning |\n|---|---|---|\n'+''.join(f'| `{a}` | {float(b):g} | {c} |\n' for a, b, c in server)
if '--write' in sys.argv: open(P, 'w').write(o); print('written')
elif not os.path.exists(P) or open(P).read() != o: print('FAIL docs/config.md does not fit the program; run config_page.py HEXED --write'); sys.exit(1)
else: print('docs/config.md fits the program')
