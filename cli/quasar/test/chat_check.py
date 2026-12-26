"""quasar_gen's prompts against llama.cpp's own formatting and tokenizer. usage: chat_check.py quasar_gen llama_chat MODEL TEMPLATE"""
import subprocess,sys,tempfile
q,l,m,t=sys.argv[1:]; txt=['hi','What is 2+2?','\\n\\nleading newlines','trailing newline\\n','tabs\\there  and   spaces ','Zażółć gęślą jaźń — 日本語のテスト 🙂👩‍👩‍👧','def f(x):\\n    return x**2  # ok\\n\\nprint(f(3))','1234567890 3.14159','It\'s "quoted" & <b>html</b>',' leading space','don\'t\\r\\nCRLF','العربية हिन्दी 한국어','{"a": [1, 2, {"b": null}]}','x'*300]
cases=[(tt,e,s,u) for u in txt for tt,e,s in (('-','-','-'),('-','off','-'),('-','low','Be brief.\\n'),(t,'-','You are terse.'),(t,'off','-'))]
f=tempfile.NamedTemporaryFile('w',suffix='.tsv'); f.write(''.join('\t'.join(c)+'\n' for c in cases)); f.flush()
want=subprocess.run([l,m,f.name],capture_output=True,text=True,check=True).stdout.split('\n')[:-1]; assert len(want)==len(cases),(len(want),len(cases))
un=lambda s:s.replace('\\n','\n').replace('\\t','\t').replace('\\r','r'); bad=0
for c,w in zip(cases,want):
    a=[q,'--model',m,'--chat','--tokenize','--prompt',un(c[3])]+(['--effort',c[1]] if c[1]!='-' else [])+(['--system',un(c[2])] if c[2]!='-' else [])+(['--chat-template',c[0]] if c[0]!='-' else [])
    r=subprocess.run(a,capture_output=True,text=True); g=r.stdout.strip()
    if g!=w: bad+=1; print('DIFF',c,'\n ',g[:300],r.stderr[:200],'\n ',w[:300])
print('CHAT %d prompts against llama.cpp: %d differ'%(len(cases),bad)); sys.exit(bad>0)
