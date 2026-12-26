import struct,sys
src,out=sys.argv[1],sys.argv[2]; R,K=512,2048
ty,be,bb={'F32':(0,1,4),'F16':(1,1,2),'Q4_0':(2,32,18),'Q4_1':(3,32,20),'Q5_0':(6,32,22),'Q5_1':(7,32,24),'Q8_0':(8,32,34),'Q2_K':(10,256,84),'Q3_K':(11,256,110),'Q4_K':(12,256,144),'Q5_K':(13,256,176),'Q6_K':(14,256,210),'IQ2_XXS':(16,256,66),'IQ2_XS':(17,256,74),'IQ3_XXS':(18,256,98),'IQ1_S':(19,256,50),'IQ4_NL':(20,32,18),'IQ3_S':(21,256,110),'IQ2_S':(22,256,82),'IQ4_XS':(23,256,136),'IQ1_M':(29,256,56),'BF16':(30,1,2),'MXFP4':(39,32,17),'NVFP4':(40,64,36),'Q1_0':(41,128,18),'Q2_0':(42,64,18),'F8_E4M3':(43,1,1)}[sys.argv[3]]
b=open(src,'rb').read(); n=R*K//be*bb; i=b.index(b'blk.0.ffn_down.weight')+21; off=(i+4+8+4+8+31)//32*32
data=None
for o in range(off-64,off+65):   # the payload runs to the end of the file, up to 31 bytes of padding
    if len(b)-o-n in range(0,32) and o%32==0: data=b[o:o+n]; break
assert data,(len(b),n,off)
h=b'GGUF'+struct.pack('<IQQ',3,1,0)+struct.pack('<Q',21)+b'blk.0.ffn_down.weight'+struct.pack('<IQQIQ',2,K,R,ty,0); h+=b'\0'*(-len(h)%32); open(out,'wb').write(h+data)
