import random,struct,sys,glob
r=random.Random(20261222); C=[b'']
C+=[s.encode() for s in ["The capital of France is","Hello, world!","  leading","trailing  ","a\n\n\nb\r\n\tc","1234567890 3.14159 1,000,000","don't DON'T we'll I'M","日本語のテキストと漢字。","Привет, как дела?","مرحبا بالعالم","हिन्दी में पाठ","ไทยภาษา","한국어 문장입니다","👩‍👩‍👧‍👦 🇫🇷 🤷🏽‍♀️","e\u0301 vs \u00e9 \u1e9b\u0323","\u200b\u00a0\u3000\ufeff","<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n","<think>\n\n</think>\n\n","<|endoftext|><|im_end|>x<|im_sta","<tool_call>{\"a\":1}</tool_call>","\0nul\0inside"]]
for p in glob.glob('candidate/engine/sc2/*.py')[:20]+glob.glob('candidate/engine/sc2/*.md')+['cli/vendor/unicode.cpp','cli/vendor/LICENSE.llama.cpp']:
    b=open(p,'rb').read(); C+=[b[:20000]]+[b[i:i+n] for i,n in ((r.randrange(len(b)),r.randrange(1,400)) for _ in range(20))]
R=[(0x20,0x7e),(0xa0,0x24f),(0x300,0x36f),(0x370,0x5ff),(0x600,0x6ff),(0x900,0x97f),(0xe00,0xe7f),(0x2000,0x206f),(0x3040,0x30ff),(0x4e00,0x9fff),(0xac00,0xd7a3),(0x1f300,0x1faff),(0x20000,0x2a6df),(0xe000,0xf8ff)]
M=['<|im_start|>','<|im_end|>','<|endoftext|>','<think>','</think>',' ','  ','\n','\t']
for _ in range(6000):
    t=''
    for _ in range(r.randrange(1,40)):
        k=r.random()
        if k<.15: t+=r.choice(M)
        elif k<.55: t+=''.join(chr(r.randrange(97,123)) for _ in range(r.randrange(1,9)))
        else: a,b=r.choice(R); t+=''.join(chr(r.randrange(a,b+1)) for _ in range(r.randrange(1,5)))
    C.append(t.encode())
for _ in range(2000): C.append(bytes(r.randrange(256) for _ in range(r.randrange(1,60))))
C+=[b'a'*5000,b' '*3000,'é'.encode()*2000]
open(sys.argv[1],'wb').write(b''.join(struct.pack('<I',len(x))+x for x in C)); print(len(C),'texts')
