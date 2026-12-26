/* made by emit.py: g751, 235 packets per block of 8 tiles */
	.text
	.globl g751_loop
	.type g751_loop,@function
	.p2align 5
g751_loop:
	{ r8=r0; r9=r1; r10=r2; r11=r3 }
	{ r12=add(r3,##8192); r13=##8192 }
	{ r28=r5; loop0(1f,r4) }
	{ r14=#64; r15=#24; r0=#8; r1=#1 }
	{ r2=#2; r3=#3; r4=#4; r5=#12 }
	{ r6=#16; r7=#20; q3=vsetq(r14) }
	{ v31=vxor(v31,v31) }
	{ v30=vmem(r28++#1) }
	{ v29=vmem(r28++#1) }
	{ v28=vmem(r28++#1) }
	{ v27=vmem(r28++#1) }
	{ v26=vmem(r28++#1) }
	{ v25=vmem(r28++#1) }
	{ v24=vmem(r28++#1) }
	{ v23=vmem(r28++#1) }
	{ v22=vmem(r28++#1) }
	{ v21=vmem(r28++#1) }
	{ v0=vmem(r8++#1) }
	{ v5=vmem(r8++#1); v3=vand(v0,v28); v16=vand(v0,v25) }
	{ v1=vmem(r8++#1); v2=vxor(v5,v3) }
	{ v3=vmem(r8++#1); v18.b=vlut32(v5.b,v22.b,#1); v6.w=vasl(v3.w,r4); v7=vxor(v1,v16) }
	{ v2.b=vlut32(v5.b,v22.b,#2); v6=vxor(v2,v6); v16.uw=vlsr(v16.uw,r4); v8=vand(v3,v27) }
	{ v7.b=vlut32(v5.b,v22.b,#0); v16=vxor(v7,v16); v9.w=vasl(v3.w,r2); v10=vand(v3,v26) }
	{ v7=vor(v7,v18); v18.b=vlut32(v1.b,v22.b,#0); v11.uw=vlsr(v3.uw,r2); v12=vand(v9,v26) }
	{ v2=vor(v7,v2); v3.b=vlut32(v1.b,v22.b,#2); v7.uw=vrotr(v3.uw,v30.uw); v13=vand(v11,v27) }
	{ v2.b|=vlut32(v5.b,v22.b,#3); v11=vand(v11,v26); v14=vand(v7,v27) }
	{ v2.b|=vlut32(v5.b,v21.b,#4); v7=vand(v9,v27); v9=vand(v7,v26) }
	{ v15=vmem(r9++#1); v2.b|=vlut32(v5.b,v21.b,#5) }
	{ v4.b=vlut32(v1.b,v22.b,#1); v17=vand(v15,v24) }
	.p2align 5
1:
	{ v2.b|=vlut32(v5.b,v21.b,#6); v4=vor(v18,v4) }
	{ v2.b|=vlut32(v5.b,v21.b,#7); v3=vor(v4,v3); v4=vmem(r8++#1) }
	{ v18=vxor(v2,v6); v3.b|=vlut32(v1.b,v22.b,#3); v19=vmem(r8++#1) }
	{ v18=vand(v18,v29); v3.b|=vlut32(v1.b,v21.b,#4); v5=vmem(r8++#1) }
	{ v2=vxor(v6,v18); v6=vxor(v2,v18); v3.b|=vlut32(v1.b,v21.b,#5) }
	{ v3.b|=vlut32(v1.b,v21.b,#6); v2=vxor(v2,v10); v8=vxor(v2,v8) }
	{ v3.b|=vlut32(v1.b,v21.b,#7); v1=vxor(v6,v11); v6=vxor(v6,v13) }
	{ v2=vxor(v3,v16); v8.ub=vlsr(v8.ub,r3); v11.b=vlut32(v2.b,v23.b,r0):nomatch; v13=vand(v5,v26) }
	{ v1=vand(v2,v29); v2.ub=vlsr(v6.ub,r3); v6.b=vlut32(v1.b,v23.b,r1):nomatch; v10=vand(v5,v27) }
	{ v8=vxor(v16,v1); v11.b=vlut32(v8.b,v23.b,r2):nomatch; v16.w=vrmpy(v11.b,v20.b); v20.tmp=vmem(r11++#1) }
	{ v1=vxor(v3,v1); v2.b=vlut32(v2.b,v23.b,r3):nomatch; v3=vxor(v8,v12); v12=vxor(v8,v7) }
	{ v16.w+=vrmpy(v11.b,v20.b); v20.tmp=vmem(r11++#1); v1=vxor(v1,v9); v9=vxor(v1,v14) }
	{ v16.w+=vrmpy(v6.b,v20.b); v20.tmp=vmem(r11++#1); v3.ub=vlsr(v12.ub,r3); v6.b=vlut32(v3.b,v23.b,r0):nomatch }
	{ v16.w+=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v1.ub=vlsr(v9.ub,r3); v2.b=vlut32(v1.b,v23.b,r1):nomatch }
	{ v0.b=vlut32(v3.b,v23.b,r2):nomatch; v16.w+=vrmpy(v6.b,v20.b); v20.tmp=vmem(r11++#1); v3.uw=vlsr(v0.uw,r1) }
	{ v1.b=vlut32(v1.b,v23.b,r3):nomatch; v3=vand(v3,v28); v14=vand(v3,v25); v6.uw=vlsr(v5.uw,r2) }
	{ v16.w+=vrmpy(v0.b,v20.b); v20.tmp=vmem(r11++#1); v0.b=vlut32(v4.b,v22.b,#1); v9=vxor(v4,v3) }
	{ v16.w+=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v2.b=vlut32(v4.b,v22.b,#0); v3.w=vasl(v3.w,r4) }
	{ v16.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1); v12=vor(v2,v0); v7.b=vlut32(v19.b,v22.b,#1) }
	{ v3=vxor(v9,v3); v0.b=vlut32(v19.b,v22.b,#0); v9.uw=vlsr(v14.uw,r4); v14=vxor(v19,v14) }
	{ v0.b=vlut32(v4.b,v22.b,#2); v7=vor(v0,v7); v9=vxor(v14,v9); v14=vand(v6,v27) }
	{ v0=vor(v12,v0); v6.b=vlut32(v19.b,v22.b,#2); v12.w=vasl(v5.w,r2); v1=vand(v6,v26) }
	{ v0.b|=vlut32(v4.b,v22.b,#3); v18=vor(v7,v6); v6=vand(v12,v27) }
	{ v0.b|=vlut32(v4.b,v21.b,#4); v12=vand(v12,v26) }
	{ v16.w+=vmpyie(v16.w,v17.h); v0.b|=vlut32(v4.b,v21.b,#5) }
	{ v0.b|=vlut32(v4.b,v21.b,#6) }
	{ v18.b|=vlut32(v19.b,v22.b,#3) }
	{ v18.b|=vlut32(v19.b,v21.b,#4) }
	{ v18.b|=vlut32(v19.b,v21.b,#5) }
	{ v0.b|=vlut32(v4.b,v21.b,#7) }
	{ v4=vxor(v0,v3); v18.b|=vlut32(v19.b,v21.b,#6); v17=vmem(r8++#1) }
	{ v4=vand(v4,v29); v18.b|=vlut32(v19.b,v21.b,#7); v19=vmem(r8++#1) }
	{ v0=vxor(v3,v4); v5=vxor(v0,v4); v3=vxor(v18,v9); v4.uw=vrotr(v5.uw,v30.uw) }
	{ v0=vand(v3,v29); v1=vxor(v0,v13); v3=vxor(v0,v10); v10=vxor(v5,v1) }
	{ v4=vxor(v9,v0); v5=vxor(v5,v14); v9=vand(v4,v26); v7=vand(v4,v27) }
	{ v1.ub=vlsr(v3.ub,r3); v3.b=vlut32(v1.b,v23.b,r0):nomatch; v4=vxor(v4,v12); v6=vxor(v4,v6) }
	{ v0=vxor(v18,v0); v5.ub=vlsr(v5.ub,r3); v10.b=vlut32(v10.b,v23.b,r1):nomatch; v2=vand(v17,v28) }
	{ v0.b=vlut32(v1.b,v23.b,r2):nomatch; v6.ub=vlsr(v6.ub,r3); v1=vxor(v0,v9); v7=vxor(v0,v7) }
	{ v3.sf=v16.w; v4.w=vrmpy(v3.b,v20.b); v20.tmp=vmem(r11++#1); v16.b=vlut32(v4.b,v23.b,r0):nomatch }
	{ v0.b=vlut32(v5.b,v23.b,r3):nomatch; v4.w+=vrmpy(v0.b,v20.b); v20.tmp=vmem(r11++#1); v5.ub=vlsr(v7.ub,r3) }
	{ v4.w+=vrmpy(v10.b,v20.b); v20.tmp=vmem(r11++#1); v6.b=vlut32(v6.b,v23.b,r2):nomatch; v10.w=vasl(v2.w,r4) }
	{ v4.w+=vrmpy(v0.b,v20.b); v20.tmp=vmem(r11++#1); v0.b=vlut32(v5.b,v23.b,r3):nomatch; v5=vand(v17,v25) }
	{ v1.b=vlut32(v1.b,v23.b,r1):nomatch; v4.w+=vrmpy(v16.b,v20.b); v20.tmp=vmem(r11++#1); v2=vxor(v19,v2) }
	{ v4.w+=vrmpy(v6.b,v20.b); v20.tmp=vmem(r11++#1); v2.b=vlut32(v19.b,v22.b,#1); v6=vxor(v2,v10) }
	{ v4.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1); v1.b=vlut32(v19.b,v22.b,#0); v10.uw=vlsr(v5.uw,r4) }
	{ v4.w+=vrmpy(v0.b,v20.b); v20.tmp=vmem(r11++#1); v0=vor(v1,v2); v1.b=vlut32(v19.b,v22.b,#2) }
	{ v0.qf32=vmpy(v3.sf,v20.sf); v20.tmp=vmem(r12++#1); v1.uw=vlsr(v15.uw,r4); v3=vor(v0,v1) }
	{ v1=vand(v1,v24); v2=vmem(r8++#1); v3.b|=vlut32(v19.b,v22.b,#3) }
	{ v5=vmem(r8++#1); v3.b|=vlut32(v19.b,v21.b,#4); v16=vxor(v2,v5) }
	{ v3.b|=vlut32(v19.b,v21.b,#5); v10=vxor(v16,v10); v9=vand(v5,v27) }
	{ v16.b=vlut32(v2.b,v22.b,#2); v7.uw=vlsr(v5.uw,r2); v18=vand(v5,v26) }
	{ v7.b=vlut32(v2.b,v22.b,#1); v12.w=vasl(v5.w,r2); v14=vand(v7,v26); v13=vand(v7,v27) }
	{ v5.b=vlut32(v2.b,v22.b,#0); v12.uw=vrotr(v5.uw,v30.uw); v11=vand(v12,v26); v8=vand(v12,v27) }
	{ v3.b|=vlut32(v19.b,v21.b,#6); v5=vor(v5,v7); v7=vand(v12,v26) }
	{ v3.b|=vlut32(v19.b,v21.b,#7); v5=vor(v5,v16); v19=vand(v12,v27) }
	{ v12=vxor(v3,v6); v5.b|=vlut32(v2.b,v22.b,#3) }
	{ v12=vand(v12,v29); v5.b|=vlut32(v2.b,v21.b,#4) }
	{ v3=vxor(v6,v12); v6=vxor(v3,v12); v5.b|=vlut32(v2.b,v21.b,#5) }
	{ v5.b|=vlut32(v2.b,v21.b,#6); v9=vxor(v3,v9); v13=vxor(v6,v13) }
	{ v5.b|=vlut32(v2.b,v21.b,#7); v2=vxor(v3,v18); v3=vxor(v6,v14) }
	{ v9=vxor(v5,v10); v13.ub=vlsr(v9.ub,r3); v14.ub=vlsr(v13.ub,r3); v6=vmem(r8++#1) }
	{ v4.w+=vmpyie(v4.w,v1.h); v1=vand(v9,v29); v2.b=vlut32(v2.b,v23.b,r0):nomatch }
	{ v1=vxor(v10,v1); v5=vxor(v5,v1); v10.b=vlut32(v13.b,v23.b,r2):nomatch; v13.uw=vlsr(v17.uw,r1) }
	{ v2.w=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v7=vxor(v1,v11); v11=vxor(v5,v7) }
	{ v1.b=vlut32(v3.b,v23.b,r1):nomatch; v2.w+=vrmpy(v10.b,v20.b); v20.tmp=vmem(r11++#1); v18=vxor(v1,v8) }
	{ v4.sf=v4.w; v5.b=vlut32(v7.b,v23.b,r0):nomatch; v7=vxor(v5,v19); v19=vmem(r8++#1) }
	{ v18.b=vlut32(v14.b,v23.b,r3):nomatch; v2.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1); v1.ub=vlsr(v18.ub,r3) }
	{ v4.qf32=vmpy(v4.sf,v20.sf); v20.tmp=vmem(r12++#1); v7.ub=vlsr(v7.ub,r3); v11.b=vlut32(v11.b,v23.b,r1):nomatch }
	{ v2.w+=vrmpy(v18.b,v20.b); v20.tmp=vmem(r11++#1); v1.b=vlut32(v1.b,v23.b,r2):nomatch; v18=vand(v13,v28) }
	{ v0.qf32=vadd(v0.qf32,v4.qf32); v4.b=vlut32(v7.b,v23.b,r3):nomatch; v2.w+=vrmpy(v5.b,v20.b); v20.tmp=vmem(r11++#1) }
	{ v2.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1); v1.b=vlut32(v6.b,v22.b,#2); v5=vxor(v6,v18) }
	{ v2.w+=vrmpy(v11.b,v20.b); v20.tmp=vmem(r11++#1); v11.b=vlut32(v6.b,v22.b,#0); v18.w=vasl(v18.w,r4) }
	{ v2.w+=vrmpy(v4.b,v20.b); v20.tmp=vmem(r11++#1); v9.b=vlut32(v6.b,v22.b,#1); v4=vxor(v5,v18) }
	{ v9=vmem(r8++#1); v11=vor(v11,v9); v13.b=vlut32(v19.b,v22.b,#0); v5=vand(v13,v25) }
	{ v1.uw=vlsr(v15.uw,r0); v11=vor(v11,v1); v18.b=vlut32(v19.b,v22.b,#2); v7=vxor(v19,v5) }
	{ v11.b|=vlut32(v6.b,v22.b,#3); v14=vand(v9,v26); v3=vand(v9,v27) }
	{ v1=vand(v1,v24); v8.b=vlut32(v19.b,v22.b,#1); v10.uw=vlsr(v9.uw,r2) }
	{ v11.b|=vlut32(v6.b,v21.b,#4); v8=vor(v13,v8); v13=vand(v10,v26) }
	{ v11.b|=vlut32(v6.b,v21.b,#5); v8=vor(v8,v18); v10=vand(v10,v27) }
	{ v2.w+=vmpyie(v2.w,v1.h); v8.b|=vlut32(v19.b,v22.b,#3) }
	{ v11.b|=vlut32(v6.b,v21.b,#6) }
	{ v8.b|=vlut32(v19.b,v21.b,#4) }
	{ v11.b|=vlut32(v6.b,v21.b,#7) }
	{ v5=vxor(v11,v4); v18.uw=vlsr(v5.uw,r4); v6.w=vasl(v9.w,r2) }
	{ v5=vand(v5,v29); v8.b|=vlut32(v19.b,v21.b,#5); v7=vxor(v7,v18) }
	{ v12=vxor(v4,v5); v4=vxor(v11,v5); v8.b|=vlut32(v19.b,v21.b,#6) }
	{ v3=vxor(v12,v14); v4=vxor(v12,v3); v10=vxor(v4,v13); v12=vxor(v4,v10) }
	{ v8.b|=vlut32(v19.b,v21.b,#7); v17=vand(v6,v26); v6=vand(v6,v27) }
	{ v3=vxor(v8,v7); v1.ub=vlsr(v4.ub,r3); v4.b=vlut32(v3.b,v23.b,r0):nomatch }
	{ v3=vand(v3,v29); v10.ub=vlsr(v12.ub,r3); v12.b=vlut32(v10.b,v23.b,r1):nomatch; v19=vmem(r8++#1) }
	{ v1=vxor(v7,v3); v3=vxor(v8,v3); v7.uw=vrotr(v9.uw,v30.uw); v8.b=vlut32(v1.b,v23.b,r2):nomatch }
	{ v1.w=vrmpy(v4.b,v20.b); v20.tmp=vmem(r11++#1); v4=vxor(v1,v17); v6=vxor(v1,v6) }
	{ v1.w+=vrmpy(v8.b,v20.b); v20.tmp=vmem(r11++#1); v7=vand(v7,v26); v8=vand(v7,v27) }
	{ v1.w+=vrmpy(v12.b,v20.b); v20.tmp=vmem(r11++#1); v6.ub=vlsr(v6.ub,r3); v8=vxor(v3,v8) }
	{ v2.sf=v2.w; v3.b=vlut32(v10.b,v23.b,r3):nomatch; v7=vxor(v3,v7); v10=vmem(r8++#1) }
	{ v6.b=vlut32(v6.b,v23.b,r2):nomatch; v8.ub=vlsr(v8.ub,r3); v12=vmem(r8++#1); v17=vand(v19,v28) }
	{ v1.w+=vrmpy(v3.b,v20.b); v20.tmp=vmem(r11++#1); v3.b=vlut32(v7.b,v23.b,r1):nomatch; v7=vxor(v10,v17) }
	{ v2.qf32=vmpy(v2.sf,v20.sf); v20.tmp=vmem(r12++#1); v4.b=vlut32(v4.b,v23.b,r0):nomatch; v9.w=vasl(v17.w,r4) }
	{ v7.b=vlut32(v8.b,v23.b,r3):nomatch; v5.uw=vlsr(v15.uw,r5); v8=vmem(r8++#1); v9=vxor(v7,v9) }
	{ v0.qf32=vadd(v0.qf32,v2.qf32); v1.w+=vrmpy(v4.b,v20.b); v20.tmp=vmem(r11++#1); v2.b=vlut32(v10.b,v22.b,#0) }
	{ v1.w+=vrmpy(v6.b,v20.b); v20.tmp=vmem(r11++#1); v6.b=vlut32(v10.b,v22.b,#2); v4=vand(v19,v25) }
	{ v1.w+=vrmpy(v3.b,v20.b); v20.tmp=vmem(r11++#1); v3=vand(v5,v24); v5.b=vlut32(v10.b,v22.b,#1) }
	{ v1.w+=vrmpy(v7.b,v20.b); v20.tmp=vmem(r11++#1); v2=vor(v2,v5); v5.b=vlut32(v12.b,v22.b,#2) }
	{ v2=vor(v2,v6); v6.b=vlut32(v12.b,v22.b,#1); v7.uw=vlsr(v4.uw,r4); v11=vand(v8,v27) }
	{ v2.b|=vlut32(v10.b,v22.b,#3); v4=vxor(v12,v4); v16=vand(v8,v26) }
	{ v2.b|=vlut32(v10.b,v21.b,#4); v17=vxor(v4,v7) }
	{ v1.w+=vmpyie(v1.w,v3.h); v3.b=vlut32(v12.b,v22.b,#0); v4.uw=vlsr(v8.uw,r2) }
	{ v2.b|=vlut32(v10.b,v21.b,#5); v3=vor(v3,v6); v6=vand(v4,v26) }
	{ v2.b|=vlut32(v10.b,v21.b,#6); v3=vor(v3,v5); v4=vand(v4,v27) }
	{ v3.b|=vlut32(v12.b,v22.b,#3) }
	{ v2.b|=vlut32(v10.b,v21.b,#7) }
	{ v10=vxor(v2,v9); v3.b|=vlut32(v12.b,v21.b,#4) }
	{ v10=vand(v10,v29); v3.b|=vlut32(v12.b,v21.b,#5) }
	{ v2=vxor(v9,v10); v9=vxor(v2,v10); v3.b|=vlut32(v12.b,v21.b,#6) }
	{ v3.b|=vlut32(v12.b,v21.b,#7); v12=vxor(v2,v16); v2=vxor(v2,v11) }
	{ v1.sf=v1.w; v6=vxor(v3,v17); v11.w=vasl(v8.w,r2); v16=vxor(v9,v6) }
	{ v2.uw=vrotr(v8.uw,v30.uw); v10.ub=vlsr(v2.ub,r3); v9=vxor(v9,v4); v4=vand(v11,v27) }
	{ v1.qf32=vmpy(v1.sf,v20.sf); v20.tmp=vmem(r12++#1); v6=vand(v6,v29); v8=vand(v2,v26) }
	{ v3=vxor(v17,v6); v6=vxor(v3,v6); v9.b=vlut32(v10.b,v23.b,r2):nomatch; v10.ub=vlsr(v9.ub,r3) }
	{ v2.b=vlut32(v12.b,v23.b,r0):nomatch; v4=vand(v11,v26); v11=vxor(v3,v4); v12=vand(v2,v27) }
	{ v0.qf32=vadd(v0.qf32,v1.qf32); v1.b=vlut32(v10.b,v23.b,r3):nomatch; v3=vxor(v3,v4); v4=vxor(v6,v12) }
	{ v2.b=vlut32(v16.b,v23.b,r1):nomatch; v11.w=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v16.ub=vlsr(v11.ub,r3) }
	{ v11.w+=vrmpy(v9.b,v20.b); v20.tmp=vmem(r11++#1); v3.b=vlut32(v3.b,v23.b,r0):nomatch; v4.ub=vlsr(v4.ub,r3) }
	{ v11.w+=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v2.b=vlut32(v16.b,v23.b,r2):nomatch; v6=vxor(v6,v8) }
	{ v11.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1); v1.b=vlut32(v4.b,v23.b,r3):nomatch; v4.uw=vlsr(v15.uw,r6) }
	{ v3.b=vlut32(v6.b,v23.b,r1):nomatch; v11.w+=vrmpy(v3.b,v20.b); v20.tmp=vmem(r11++#1); v4=vand(v4,v24) }
	{ v11.w+=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v2.uw=vlsr(v19.uw,r1); v19.uw=vlsr(v15.uw,r7) }
	{ v11.w+=vrmpy(v3.b,v20.b); v20.tmp=vmem(r11++#1); v2=vand(v2,v28); v3=vand(v2,v25) }
	{ v11.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1); v1=vand(v19,v24) }
	{ v11.w+=vmpyie(v11.w,v4.h); v4=vmem(r8++#1); v19.w=vasl(v2.w,r4) }
	{ v2=vmem(r8++#1); v6=vxor(v4,v2); v8.uw=vlsr(v3.uw,r4) }
	{ v3.sf=v11.w; v11=vmem(r8++#1); v16.b=vlut32(v4.b,v22.b,#1); v9=vxor(v2,v3) }
	{ v6.b=vlut32(v4.b,v22.b,#2); v19=vxor(v6,v19); v10=vand(v11,v26); v12=vand(v11,v27) }
	{ v3.qf32=vmpy(v3.sf,v20.sf); v20.tmp=vmem(r12++#1); v17.b=vlut32(v4.b,v22.b,#0); v5.uw=vlsr(v11.uw,r2) }
	{ v8=vor(v17,v16); v9.b=vlut32(v2.b,v22.b,#1); v16=vxor(v9,v8); v17.w=vasl(v11.w,r2) }
	{ v0.qf32=vadd(v0.qf32,v3.qf32); v6=vor(v8,v6); v3.b=vlut32(v2.b,v22.b,#0); v8=vand(v5,v27) }
	{ v6.b|=vlut32(v4.b,v22.b,#3); v7=vor(v3,v9); v3=vand(v17,v26) }
	{ v5.b=vlut32(v2.b,v22.b,#2); v11.uw=vrotr(v11.uw,v30.uw); v17=vand(v5,v26); v9=vand(v17,v27) }
	{ v6.b|=vlut32(v4.b,v21.b,#4); v5=vor(v7,v5); v7=vand(v11,v26) }
	{ v6.b|=vlut32(v4.b,v21.b,#5); v11=vand(v11,v27) }
	{ v6.b|=vlut32(v4.b,v21.b,#6) }
	{ v5.b|=vlut32(v2.b,v22.b,#3) }
	{ v6.b|=vlut32(v4.b,v21.b,#7) }
	{ v4=vxor(v6,v19); v5.b|=vlut32(v2.b,v21.b,#4) }
	{ v18=vand(v4,v29); v5.b|=vlut32(v2.b,v21.b,#5) }
	{ v6=vxor(v19,v18); v18=vxor(v6,v18); v5.b|=vlut32(v2.b,v21.b,#6) }
	{ v5.b|=vlut32(v2.b,v21.b,#7); v2=vxor(v6,v12); v8=vxor(v18,v8) }
	{ v6=vxor(v5,v16); v10=vxor(v6,v10); v17=vxor(v18,v17) }
	{ v2=vand(v6,v29); v6.ub=vlsr(v2.ub,r3); v8.ub=vlsr(v8.ub,r3); v18=vmem(r8++#1) }
	{ v2=vxor(v16,v2); v5=vxor(v5,v2); v16.b=vlut32(v17.b,v23.b,r1):nomatch; v17=vmem(r8++#1) }
	{ v2.b=vlut32(v8.b,v23.b,r3):nomatch; v3=vxor(v2,v3); v8=vxor(v2,v9); v9=vxor(v5,v11) }
	{ v4.b=vlut32(v10.b,v23.b,r0):nomatch; v5=vxor(v5,v7); v7=vmem(r8++#1); v10=vand(v18,v28) }
	{ v19.b=vlut32(v6.b,v23.b,r2):nomatch; v6.ub=vlsr(v8.ub,r3); v8=vmem(r8++#1); v11=vxor(v17,v10) }
	{ v3.w=vrmpy(v4.b,v20.b); v20.tmp=vmem(r11++#1); v4.b=vlut32(v3.b,v23.b,r0):nomatch; v9.ub=vlsr(v9.ub,r3) }
	{ v3.w+=vrmpy(v19.b,v20.b); v20.tmp=vmem(r11++#1); v6.b=vlut32(v6.b,v23.b,r2):nomatch; v10.w=vasl(v10.w,r4) }
	{ v3.w+=vrmpy(v16.b,v20.b); v20.tmp=vmem(r11++#1); v9.b=vlut32(v9.b,v23.b,r3):nomatch; v10=vxor(v11,v10) }
	{ v3.w+=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v2.b=vlut32(v5.b,v23.b,r1):nomatch; v5=vand(v18,v25) }
	{ v3.w+=vrmpy(v4.b,v20.b); v20.tmp=vmem(r11++#1); v4.b=vlut32(v17.b,v22.b,#0); v13=vxor(v7,v5) }
	{ v3.w+=vrmpy(v6.b,v20.b); v20.tmp=vmem(r11++#1); v5.b=vlut32(v17.b,v22.b,#1); v6.uw=vlsr(v5.uw,r4) }
	{ v3.w+=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v2=vor(v4,v5); v4.b=vlut32(v17.b,v22.b,#2) }
	{ v3.w+=vrmpy(v9.b,v20.b); v20.tmp=vmem(r11++#1); v2=vor(v2,v4); v4.b=vlut32(v7.b,v22.b,#1) }
	{ v3.w+=vmpyie(v3.w,v1.h); v1.b=vlut32(v7.b,v22.b,#0); v6=vxor(v13,v6) }
	{ v2.b|=vlut32(v17.b,v22.b,#3); v1=vor(v1,v4); v4=vand(v8,v27) }
	{ v3.sf=v3.w; v13.b=vlut32(v7.b,v22.b,#2); v9=vand(v8,v26) }
	{ v2.b|=vlut32(v17.b,v21.b,#4); v1=vor(v1,v13) }
	{ v3.qf32=vmpy(v3.sf,v20.sf); v20.tmp=vmem(r12++#1); v1.b|=vlut32(v7.b,v22.b,#3) }
	{ v2.b|=vlut32(v17.b,v21.b,#5) }
	{ v0.qf32=vadd(v0.qf32,v3.qf32); v3.uw=vlsr(v8.uw,r2) }
	{ v2.b|=vlut32(v17.b,v21.b,#6); v3=vand(v3,v26); v13=vand(v3,v27) }
	{ v2.b|=vlut32(v17.b,v21.b,#7) }
	{ v17=vxor(v2,v10); v1.b|=vlut32(v7.b,v21.b,#4) }
	{ v17=vand(v17,v29); v1.b|=vlut32(v7.b,v21.b,#5) }
	{ v2=vxor(v10,v17); v8=vxor(v2,v17); v11.w=vasl(v8.w,r2); v10.uw=vrotr(v8.uw,v30.uw) }
	{ v1.b|=vlut32(v7.b,v21.b,#6); v4=vxor(v2,v4); v13=vxor(v8,v13) }
	{ v1.b|=vlut32(v7.b,v21.b,#7); v2=vxor(v2,v9); v17=vand(v10,v26) }
	{ v3=vxor(v1,v6); v4.ub=vlsr(v4.ub,r3); v8=vxor(v8,v3); v13.ub=vlsr(v13.ub,r3) }
	{ v2=vand(v3,v29); v3.b=vlut32(v2.b,v23.b,r0):nomatch; v11=vand(v11,v26); v7=vand(v11,v27) }
	{ v1=vxor(v6,v2); v2=vxor(v1,v2); v6.b=vlut32(v8.b,v23.b,r1):nomatch; v8=vand(v10,v27) }
	{ v14.b=vlut32(v4.b,v23.b,r2):nomatch; v3.w=vrmpy(v3.b,v20.b); v20.tmp=vmem(r11++#1); v4=vxor(v2,v8) }
	{ v1.b=vlut32(v13.b,v23.b,r3):nomatch; v11=vxor(v1,v11); v2=vxor(v1,v7); v9=vxor(v2,v17) }
	{ v3.w+=vrmpy(v14.b,v20.b); v20.tmp=vmem(r11++#1); v4.ub=vlsr(v4.ub,r3); v14.uw=vlsr(v15.uw,r15) }
	{ v3.w+=vrmpy(v6.b,v20.b); v20.tmp=vmem(r11++#1); v2.ub=vlsr(v2.ub,r3); v6.b=vlut32(v11.b,v23.b,r0):nomatch }
	{ v3.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1); v4.b=vlut32(v4.b,v23.b,r3):nomatch; v1=vand(v14,v24) }
	{ v2.b=vlut32(v2.b,v23.b,r2):nomatch; v3.w+=vrmpy(v6.b,v20.b); v20.tmp=vmem(r11++#1); v6.uw=vlsr(v18.uw,r1) }
	{ v6.b=vlut32(v9.b,v23.b,r1):nomatch; v9=vmem(r8++#1); v18=vand(v6,v28); v14=vand(v6,v25) }
	{ v3.w+=vrmpy(v2.b,v20.b); v20.tmp=vmem(r11++#1); v19=vxor(v9,v18); v2.uw=vrotr(v15.uw,v30.uw) }
	{ v3.w+=vrmpy(v6.b,v20.b); v20.tmp=vmem(r11++#1); v6.b=vlut32(v9.b,v22.b,#2); v18.w=vasl(v18.w,r4) }
	{ v3.w+=vrmpy(v4.b,v20.b); v20.tmp=vmem(r11++#1); v4.b=vlut32(v9.b,v22.b,#0); v18=vxor(v19,v18) }
	{ v3.w+=vmpyie(v3.w,v1.h); v1=vmem(r8++#1); v17.b=vlut32(v9.b,v22.b,#1) }
	{ v4=vmem(r8++#1); v14=vor(v4,v17); v17.uw=vlsr(v14.uw,r4); v19=vxor(v1,v14) }
	{ v3.sf=v3.w; v6=vor(v14,v6); v14.b=vlut32(v1.b,v22.b,#1); v15=vand(v4,v26) }
	{ v6.b|=vlut32(v9.b,v22.b,#3); v17=vxor(v19,v17); v19=vand(v4,v27) }
	{ v3.qf32=vmpy(v3.sf,v20.sf); v20.tmp=vmem(r12++#1); v11.b=vlut32(v1.b,v22.b,#0); v7.uw=vlsr(v4.uw,r2) }
	{ v6.b|=vlut32(v9.b,v21.b,#4); v11=vor(v11,v14); v12=vand(v7,v27) }
	{ v2.qf32=vadd(v0.qf32,v3.qf32); v0.b=vlut32(v1.b,v22.b,#2); v16=vand(v7,v26); v3=vand(v2,v24) }
	{ v6.b|=vlut32(v9.b,v21.b,#5); v0=vor(v11,v0) }
	{ v6.b|=vlut32(v9.b,v21.b,#6) }
	{ v0.b|=vlut32(v1.b,v22.b,#3) }
	{ v0.b|=vlut32(v1.b,v21.b,#4) }
	{ v6.b|=vlut32(v9.b,v21.b,#7) }
	{ v9=vxor(v6,v18); v0.b|=vlut32(v1.b,v21.b,#5) }
	{ v10=vand(v9,v29); v0.b|=vlut32(v1.b,v21.b,#6) }
	{ v8=vxor(v18,v10); v1=vxor(v6,v10); v0.b|=vlut32(v1.b,v21.b,#7) }
	{ v8=vxor(v0,v17); v15=vxor(v8,v15); v16=vxor(v8,v19); v19=vxor(v1,v16) }
	{ v1=vand(v8,v29); v9.w=vasl(v4.w,r2); v4.uw=vrotr(v4.uw,v30.uw); v8=vxor(v1,v12) }
	{ v0=vxor(v0,v1); v15.ub=vlsr(v16.ub,r3); v16.b=vlut32(v15.b,v23.b,r0):nomatch; v12=vand(v9,v26) }
	{ v1=vxor(v17,v1); v8.ub=vlsr(v8.ub,r3); v9.b=vlut32(v19.b,v23.b,r1):nomatch; v17=vand(v9,v27) }
	{ v1.b=vlut32(v15.b,v23.b,r2):nomatch; v12=vxor(v1,v12); v15=vxor(v1,v17); v17=vand(v4,v26) }
	{ v4.w=vrmpy(v16.b,v20.b); v20.tmp=vmem(r11++#1); v16=vxor(v0,v17); v17=vand(v4,v27) }
	{ v4.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1); v1.ub=vlsr(v15.ub,r3); v14.b=vlut32(v12.b,v23.b,r0):nomatch }
	{ v0.b=vlut32(v8.b,v23.b,r3):nomatch; v4.w+=vrmpy(v9.b,v20.b); v20.tmp=vmem(r11++#1); v8=vxor(v0,v17) }
	{ v1.b=vlut32(v1.b,v23.b,r2):nomatch }
	{ v4.w+=vrmpy(v0.b,v20.b); v20.tmp=vmem(r11++#1); v0.ub=vlsr(v8.ub,r3); v8.b=vlut32(v16.b,v23.b,r1):nomatch }
	{ v4.w+=vrmpy(v14.b,v20.b); v20.tmp=vmem(r11++#1) }
	{ v0.b=vlut32(v0.b,v23.b,r3):nomatch; v4.w+=vrmpy(v1.b,v20.b); v20.tmp=vmem(r11++#1) }
	{ v4.w+=vrmpy(v8.b,v20.b); v20.tmp=vmem(r11++#1) }
	{ v4.w+=vrmpy(v0.b,v20.b); v20.tmp=vmem(r11++#1) }
	{ v4.w+=vmpyie(v4.w,v3.h); r11=add(r11,#1024); v3=vmemu(r10+#0) }
	{ r10=add(r10,#64) }
	{ v3.sf=v4.w; v1:0.qf32=vmpy(v3.hf,v20.hf); v20.tmp=vmem(r28+#1) }
	{ v8=vand(q3,v0); v0=vand(q3,v1) }
	{ v3.qf32=vmpy(v3.sf,v20.sf); v20.tmp=vmem(r12++#1) }
	{ r12=add(r12,r13); v0=vror(v0,r14) }
	{ v1.qf32=vadd(v2.qf32,v3.qf32); v2=vor(v8,v0); v0=vmem(r8++#1) }
	{ v5=vmem(r8++#1); v3=vand(v0,v28); v16=vand(v0,v25) }
	{ v4.qf32=vmpy(v1.qf32,v2.qf32); v1=vmem(r8++#1); v2=vxor(v5,v3) }
	{ v3=vmem(r8++#1); v18.b=vlut32(v5.b,v22.b,#1); v6.w=vasl(v3.w,r4); v7=vxor(v1,v16) }
	{ v2.b=vlut32(v5.b,v22.b,#2); v6=vxor(v2,v6); v16.uw=vlsr(v16.uw,r4); v8=vand(v3,v27) }
	{ v7.b=vlut32(v5.b,v22.b,#0); v16=vxor(v7,v16); v9.w=vasl(v3.w,r2); v10=vand(v3,v26) }
	{ v7=vor(v7,v18); v18.b=vlut32(v1.b,v22.b,#0); v11.uw=vlsr(v3.uw,r2); v12=vand(v9,v26) }
	{ v2=vor(v7,v2); v3.b=vlut32(v1.b,v22.b,#2); v7.uw=vrotr(v3.uw,v30.uw); v13=vand(v11,v27) }
	{ v2.b|=vlut32(v5.b,v22.b,#3); v11=vand(v11,v26); v14=vand(v7,v27) }
	{ v2.b|=vlut32(v5.b,v21.b,#4); v7=vand(v9,v27); v9=vand(v7,v26) }
	{ v15=vmem(r9++#1); v2.b|=vlut32(v5.b,v21.b,#5) }
	{ v31.qf32=vadd(v31.qf32,v4.qf32); v4.b=vlut32(v1.b,v22.b,#1); v17=vand(v15,v24) }:endloop0
	{ v31.sf=v31.qf32 }
	{ vmem(r28+#0)=v31 }
	{ jumpr r31 }
	.size g751_loop,.-g751_loop
