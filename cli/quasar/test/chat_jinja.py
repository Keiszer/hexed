"""chat_jinja.py CHAT_TOOL MODEL...: prompts with tools, calls and reasoning, rendered by us and by Python's Jinja set up as Hugging Face does."""
import json, os, re, subprocess, sys, itertools
import jinja2, jinja2.sandbox
exec(open(os.path.dirname(os.path.abspath(__file__))+'/chat_safety.py').read().split('def vocab(')[1].join(['import struct\ndef vocab(', '']).split('def ask(')[0])
def stop(m): raise jinja2.TemplateError(m)
env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols']); env.filters['tojson'] = lambda x, **k: json.dumps(x, ensure_ascii=False, **k); env.globals['raise_exception'] = stop; env.globals['strftime_now'] = __import__('time').strftime
tool = lambda n, d, p: {'type': 'function', 'function': {'name': n, 'description': d, 'parameters': {'type': 'object', 'properties': p, 'required': list(p)}}}
tools = [tool('read', 'Reads "a" file\nüber <path> & more', {'path': {'type': 'string', 'enum': ['a', 'b/ç']}}), tool('calc', '', {'x': {'type': 'number', 'default': 1.5}, 'deep': {'type': 'object', 'properties': {'l': {'type': 'array', 'items': {'type': ['string', 'null']}}}}})]
call = lambda n, a, i='1': {'id': i, 'type': 'function', 'function': {'name': n, 'arguments': a}}
sys_, u = {'role': 'system', 'content': 'Be brief. 日本'}, lambda t: {'role': 'user', 'content': t}; A = lambda c='', **k: {'role': 'assistant', 'content': c, **k}; R = lambda c, i='1': {'role': 'tool', 'tool_call_id': i, 'content': c}
talks = [[u('hi')], [sys_, u('hi')], [u('a'), A('b'), u('c')], [u('a'), A('b', reasoning_content='why\n'), u('c'), A('d', reasoning_content='so'), u('e')], [sys_, u('a'), A('see', reasoning_content='r', tool_calls=[call('read', {'path': 'x "y"\nz'})]), R('text\nof file')], [u('a'), A(tool_calls=[call('calc', {'x': 1.5, 'deep': {'l': ['a', None, True, 2]}}), call('read', {'path': 'é'}, '2')]), R('2nd', '2'), R('1st', '1'), u('and?')], [u('a'), A(tool_calls=[call('read', {})]), R(''), A('done'), u(' \n x \n ')]]
bad = n = both = 0
for m in sys.argv[2:]:
    tokens, _, t = vocab(m); T = env.from_string(re.sub(r'\{%-? *(end)?generation *-?%\}', lambda x: x[0].replace('endgeneration', 'endif').replace('generation', 'if true'), t)); reqs = []
    for talk, tl, e in itertools.product(talks, (None, tools), (None, 'low', 'off')): reqs.append({'messages': talk, **({'tools': tl} if tl else {}), **({'effort': e} if e else {})})
    out = subprocess.run([sys.argv[1], m], input=''.join(json.dumps(r)+'\n' for r in reqs), capture_output=True, text=True, env={**os.environ, 'TEXT': '1'}).stdout.splitlines(); assert len(out) == len(reqs)
    for r, o in zip(reqs, out):
        n += 1; k = {'reasoning_effort': r['effort']} if 'effort' in r else {}; k.update({'enable_thinking': r['effort'] != 'off'} if 'effort' in r else {})
        try: want = T.render(messages=r['messages'], tools=r.get('tools'), add_generation_prompt=True, bos_token=vocab.ends[0], eos_token=vocab.ends[1], **k)
        except jinja2.TemplateError as x: want = None
        got = None if o.startswith('!') else json.loads(o)
        if got != want: bad += 1; print('FAIL', json.dumps(r)[:300], '\n  ours', repr(got)[-300:], '\n  Jinja', repr(want)[-300:])
        both += got is not None
print(f'{n-bad} of {n} prompts are the same as from Python\'s Jinja, {both} of them not refused by both'); sys.exit(bool(bad))
