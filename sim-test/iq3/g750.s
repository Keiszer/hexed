/* made by emit.py: g750, 216 packets per block of 8 tiles */
	.text
	.globl g750_loop
	.type g750_loop,@function
	.p2align 5
g750_loop:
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
	{ v1=vmem(r8++#1) }
	{ v0=vmem(r8++#1) }
	.p2align 5
1:
	{ v2=vmem(r8++#1); v3.b=vlut32(v1.b,v24.b,#1) }
	{ v4.b=vlut32(v1.b,v24.b,#0); v5=vand(v2,v27); v6=vand(v2,v28); v7=vmem(r8++#1) }
	{ v3=vor(v4,v3); v4.b=vlut32(v1.b,v24.b,#2); v8.uw=vlsr(v2.uw,r2); v9=vmem(r8++#1) }
	{ v3=vor(v3,v4); v4.b=vlut32(v0.b,v24.b,#0); v8=vand(v8,v27); v10=vand(v8,v28) }
	{ v3.b|=vlut32(v1.b,v24.b,#3); v11=vmem(r8++#1) }
	{ v12.b=vlut32(v0.b,v24.b,#2); v13.w=vasl(v2.w,r2); v14=vand(v11,v27); v15=vand(v11,v28) }
	{ v3.b|=vlut32(v1.b,v23.b,#4); v13=vand(v13,v27); v16=vand(v13,v28) }
	{ v2=vmem(r9++#1); v17.b=vlut32(v0.b,v24.b,#1); v18.uw=vrotr(v2.uw,v30.uw) }
	{ v3.b|=vlut32(v1.b,v23.b,#5); v4=vor(v4,v17); v17=vand(v18,v27) }
	{ v3.b|=vlut32(v1.b,v23.b,#6); v4=vor(v4,v12); v12=vand(v18,v28) }
	{ v4.b|=vlut32(v0.b,v24.b,#3); v18=vand(v2,v26) }
	{ v3.b|=vlut32(v1.b,v23.b,#7) }
	{ v19=vxor(v3,v1); v4.b|=vlut32(v0.b,v23.b,#4) }
	{ v19=vand(v19,v29); v4.b|=vlut32(v0.b,v23.b,#5) }
	{ v1=vxor(v1,v19); v3=vxor(v3,v19); v4.b|=vlut32(v0.b,v23.b,#6) }
	{ v4.b|=vlut32(v0.b,v23.b,#7); v1=vxor(v1,v5); v5=vxor(v1,v6) }
	{ v3=vxor(v4,v0); v8=vxor(v3,v8); v20=vxor(v3,v10); v10.b=vlut32(v7.b,v24.b,#1) }
	{ v1=vand(v3,v29); v3.ub=vlsr(v5.ub,r3); v5.b=vlut32(v1.b,v25.b,r0):nomatch }
	{ v0=vxor(v0,v1); v1=vxor(v4,v1); v4.ub=vlsr(v20.ub,r3); v21.b=vlut32(v8.b,v25.b,r1):nomatch }
	{ v0.b=vlut32(v3.b,v25.b,r2):nomatch; v3=vxor(v0,v13); v13=vxor(v0,v16); v16=vxor(v1,v17) }
	{ v1.b=vlut32(v4.b,v25.b,r3):nomatch; v4.w=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v5=vxor(v1,v12) }
	{ v4.w+=vrmpy(v21.b,v22.b); v22.tmp=vmem(r11++#1); v3.ub=vlsr(v13.ub,r3); v13.b=vlut32(v3.b,v25.b,r0):nomatch }
	{ v4.w+=vrmpy(v0.b,v22.b); v22.tmp=vmem(r11++#1); v0.ub=vlsr(v5.ub,r3); v5.b=vlut32(v16.b,v25.b,r1):nomatch }
	{ v4.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1.b=vlut32(v3.b,v25.b,r2):nomatch; v3.uw=vlsr(v11.uw,r2) }
	{ v0.b=vlut32(v0.b,v25.b,r3):nomatch; v4.w+=vrmpy(v13.b,v22.b); v22.tmp=vmem(r11++#1); v13=vand(v3,v28) }
	{ v4.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v3.b=vlut32(v7.b,v24.b,#0); v5=vand(v3,v27) }
	{ v4.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1=vor(v3,v10); v3.b=vlut32(v7.b,v24.b,#2) }
	{ v4.w+=vrmpy(v0.b,v22.b); v22.tmp=vmem(r11++#1); v0=vor(v1,v3); v1.b=vlut32(v9.b,v24.b,#1) }
	{ v4.w+=vmpyie(v4.w,v18.h); v0.b|=vlut32(v7.b,v24.b,#3) }
	{ v18.b=vlut32(v9.b,v24.b,#2); v3.w=vasl(v11.w,r2); v10=vmem(r8++#1) }
	{ v0.b|=vlut32(v7.b,v23.b,#4); v3=vand(v3,v27); v16=vand(v3,v28) }
	{ v11.b=vlut32(v9.b,v24.b,#0); v21.uw=vrotr(v11.uw,v30.uw); v12=vmem(r8++#1) }
	{ v0.b|=vlut32(v7.b,v23.b,#5); v1=vor(v11,v1); v11=vand(v21,v28) }
	{ v0.b|=vlut32(v7.b,v23.b,#6); v1=vor(v1,v18); v18=vand(v21,v27) }
	{ v0.b|=vlut32(v7.b,v23.b,#7); v17=vmem(r8++#1) }
	{ v21=vxor(v0,v7); v1.b|=vlut32(v9.b,v24.b,#3); v8=vand(v17,v27) }
	{ v21=vand(v21,v29); v1.b|=vlut32(v9.b,v23.b,#4); v20=vand(v17,v28) }
	{ v0=vxor(v7,v21); v7=vxor(v0,v21); v1.b|=vlut32(v9.b,v23.b,#5) }
	{ v1.b|=vlut32(v9.b,v23.b,#6); v0=vxor(v0,v14); v14=vxor(v0,v15) }
	{ v1.b|=vlut32(v9.b,v23.b,#7); v5=vxor(v7,v5); v7=vxor(v7,v13) }
	{ v0=vxor(v1,v9); v14.ub=vlsr(v14.ub,r3); v13.b=vlut32(v0.b,v25.b,r0):nomatch }
	{ v0=vand(v0,v29); v5.ub=vlsr(v7.ub,r3); v7.b=vlut32(v5.b,v25.b,r1):nomatch }
	{ v0.sf=v4.w; v1=vxor(v9,v0); v4=vxor(v1,v0); v9.b=vlut32(v14.b,v25.b,r2):nomatch }
	{ v1=vxor(v1,v3); v3=vxor(v1,v16); v4=vxor(v4,v18); v11=vxor(v4,v11) }
	{ v5.b=vlut32(v5.b,v25.b,r3):nomatch; v13.w=vrmpy(v13.b,v22.b); v22.tmp=vmem(r11++#1); v16.uw=vlsr(v17.uw,r2) }
	{ v13.w+=vrmpy(v7.b,v22.b); v22.tmp=vmem(r11++#1); v1.b=vlut32(v1.b,v25.b,r0):nomatch; v7.ub=vlsr(v11.ub,r3) }
	{ v13.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r11++#1); v21.ub=vlsr(v3.ub,r3); v3.b=vlut32(v4.b,v25.b,r1):nomatch }
	{ v13.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v5.b=vlut32(v7.b,v25.b,r3):nomatch; v14=vand(v16,v28) }
	{ v1.b=vlut32(v21.b,v25.b,r2):nomatch; v13.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v6=vand(v16,v27) }
	{ v13.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v3.b=vlut32(v10.b,v24.b,#0); v16.w=vasl(v17.w,r2) }
	{ v13.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1.b=vlut32(v10.b,v24.b,#1); v21=vand(v16,v27) }
	{ v13.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v1=vor(v3,v1); v3.b=vlut32(v10.b,v24.b,#2) }
	{ v0.qf32=vmpy(v0.sf,v22.sf); v22.tmp=vmem(r12++#1); v19=vor(v1,v3); v1.b=vlut32(v12.b,v24.b,#2) }
	{ v19.b|=vlut32(v10.b,v24.b,#3); v16=vand(v16,v28) }
	{ v19.b|=vlut32(v10.b,v23.b,#4) }
	{ v17.b=vlut32(v12.b,v24.b,#0); v3.uw=vrotr(v17.uw,v30.uw); v9=vmem(r8++#1) }
	{ v11.uw=vlsr(v2.uw,r4); v3.b=vlut32(v12.b,v24.b,#1); v5=vand(v3,v27); v7=vand(v3,v28) }
	{ v3=vand(v11,v26); v19.b|=vlut32(v10.b,v23.b,#5); v11=vor(v17,v3) }
	{ v19.b|=vlut32(v10.b,v23.b,#6); v1=vor(v11,v1); v11=vmem(r8++#1) }
	{ v13.w+=vmpyie(v13.w,v3.h); v19.b|=vlut32(v10.b,v23.b,#7) }
	{ v3=vxor(v19,v10); v1.b|=vlut32(v12.b,v24.b,#3); v17=vmem(r8++#1) }
	{ v3=vand(v3,v29); v1.b|=vlut32(v12.b,v23.b,#4); v4=vand(v17,v28) }
	{ v3=vxor(v10,v3); v10=vxor(v19,v3); v1.b|=vlut32(v12.b,v23.b,#5) }
	{ v1.b|=vlut32(v12.b,v23.b,#6); v8=vxor(v3,v8); v14=vxor(v10,v14) }
	{ v1.b|=vlut32(v12.b,v23.b,#7); v3=vxor(v3,v20); v18=vxor(v10,v6) }
	{ v8=vxor(v1,v12); v14.b=vlut32(v8.b,v25.b,r0):nomatch; v6.ub=vlsr(v14.ub,r3); v19=vand(v17,v27) }
	{ v3=vand(v8,v29); v8.ub=vlsr(v3.ub,r3); v18.b=vlut32(v18.b,v25.b,r1):nomatch }
	{ v1=vxor(v12,v3); v3=vxor(v1,v3); v12.w=vrmpy(v14.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v1.b=vlut32(v8.b,v25.b,r2):nomatch; v5=vxor(v1,v21); v8=vxor(v1,v16); v16=vxor(v3,v5) }
	{ v3.b=vlut32(v6.b,v25.b,r3):nomatch; v12.w+=vrmpy(v18.b,v22.b); v22.tmp=vmem(r11++#1); v6=vxor(v3,v7) }
	{ v12.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v21.ub=vlsr(v8.ub,r3); v1.b=vlut32(v5.b,v25.b,r0):nomatch }
	{ v12.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v3.ub=vlsr(v6.ub,r3); v6.b=vlut32(v16.b,v25.b,r1):nomatch }
	{ v1.sf=v13.w; v13.b=vlut32(v21.b,v25.b,r2):nomatch; v12.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v3.b=vlut32(v3.b,v25.b,r3):nomatch; v12.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1); v6.uw=vlsr(v17.uw,r2) }
	{ v12.w+=vrmpy(v13.b,v22.b); v22.tmp=vmem(r11++#1); v13.b=vlut32(v9.b,v24.b,#1); v21=vand(v6,v27) }
	{ v12.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v3.b=vlut32(v9.b,v24.b,#0); v6=vand(v6,v28) }
	{ v1.qf32=vmpy(v1.sf,v22.sf); v22.tmp=vmem(r12++#1); v3=vor(v3,v13); v13.b=vlut32(v9.b,v24.b,#2) }
	{ v3=vor(v3,v13); v13.b=vlut32(v11.b,v24.b,#0); v16.uw=vrotr(v17.uw,v30.uw) }
	{ v0.qf32=vadd(v0.qf32,v1.qf32); v1.b=vlut32(v11.b,v24.b,#2); v16=vand(v16,v27); v5=vand(v16,v28) }
	{ v3.b|=vlut32(v9.b,v24.b,#3) }
	{ v3.b|=vlut32(v9.b,v23.b,#4) }
	{ v17.b=vlut32(v11.b,v24.b,#1); v8.w=vasl(v17.w,r2) }
	{ v3.b|=vlut32(v9.b,v23.b,#5); v13=vor(v13,v17); v17=vand(v8,v27) }
	{ v3.b|=vlut32(v9.b,v23.b,#6); v1=vor(v13,v1); v8=vand(v8,v28) }
	{ v1.b|=vlut32(v11.b,v24.b,#3); v13=vmem(r8++#1) }
	{ v1.b|=vlut32(v11.b,v23.b,#4); v7=vmem(r8++#1) }
	{ v3.b|=vlut32(v9.b,v23.b,#7); v18=vmem(r8++#1) }
	{ v14=vxor(v3,v9); v1.b|=vlut32(v11.b,v23.b,#5); v10=vand(v18,v27) }
	{ v14=vand(v14,v29); v1.b|=vlut32(v11.b,v23.b,#6); v20=vand(v18,v28) }
	{ v3=vxor(v9,v14); v9=vxor(v3,v14); v1.b|=vlut32(v11.b,v23.b,#7) }
	{ v3=vxor(v1,v11); v15=vxor(v3,v19); v4=vxor(v3,v4); v6=vxor(v9,v6) }
	{ v3.uw=vlsr(v2.uw,r0); v9=vand(v3,v29); v21=vxor(v9,v21); v19.b=vlut32(v13.b,v24.b,#1) }
	{ v1=vxor(v11,v9); v4=vxor(v1,v9); v9.ub=vlsr(v4.ub,r3); v15.b=vlut32(v15.b,v25.b,r0):nomatch }
	{ v5.ub=vlsr(v6.ub,r3); v6.b=vlut32(v21.b,v25.b,r1):nomatch; v17=vxor(v1,v17); v21=vxor(v4,v5) }
	{ v4.b=vlut32(v9.b,v25.b,r2):nomatch; v9.w=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v15=vxor(v4,v16) }
	{ v1.b=vlut32(v5.b,v25.b,r3):nomatch; v9.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1); v5=vxor(v1,v8) }
	{ v3=vand(v3,v26); v9.w+=vrmpy(v4.b,v22.b); v22.tmp=vmem(r11++#1); v4.b=vlut32(v15.b,v25.b,r1):nomatch }
	{ v9.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1.ub=vlsr(v5.ub,r3); v5.b=vlut32(v17.b,v25.b,r0):nomatch }
	{ v12.w+=vmpyie(v12.w,v3.h); v3.ub=vlsr(v21.ub,r3); v21.b=vlut32(v13.b,v24.b,#0) }
	{ v1.b=vlut32(v1.b,v25.b,r2):nomatch; v9.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v5=vor(v21,v19) }
	{ v3.sf=v12.w; v4.b=vlut32(v3.b,v25.b,r3):nomatch; v9.w+=vrmpy(v4.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v9.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1.uw=vlsr(v2.uw,r5); v12.b=vlut32(v13.b,v24.b,#2) }
	{ v9.w+=vrmpy(v4.b,v22.b); v22.tmp=vmem(r11++#1); v4=vor(v5,v12); v5.b=vlut32(v7.b,v24.b,#1) }
	{ v3.qf32=vmpy(v3.sf,v22.sf); v22.tmp=vmem(r12++#1); v4.b|=vlut32(v13.b,v24.b,#3) }
	{ v1=vand(v1,v26); v4.b|=vlut32(v13.b,v23.b,#4) }
	{ v0.qf32=vadd(v0.qf32,v3.qf32); v3.b=vlut32(v7.b,v24.b,#0) }
	{ v3=vor(v3,v5); v5.b=vlut32(v7.b,v24.b,#2); v12.uw=vlsr(v18.uw,r2) }
	{ v4.b|=vlut32(v13.b,v23.b,#5); v3=vor(v3,v5); v5=vand(v12,v27) }
	{ v4.b|=vlut32(v13.b,v23.b,#6); v12=vand(v12,v28) }
	{ v9.w+=vmpyie(v9.w,v1.h); v4.b|=vlut32(v13.b,v23.b,#7) }
	{ v1=vxor(v4,v13); v3.b|=vlut32(v7.b,v24.b,#3); v19=vmem(r8++#1) }
	{ v1=vand(v1,v29); v3.b|=vlut32(v7.b,v23.b,#4); v21=vmem(r8++#1) }
	{ v1=vxor(v13,v1); v4=vxor(v4,v1); v3.b|=vlut32(v7.b,v23.b,#5) }
	{ v3.b|=vlut32(v7.b,v23.b,#6); v5=vxor(v1,v20); v20=vxor(v4,v5) }
	{ v3.b|=vlut32(v7.b,v23.b,#7); v1=vxor(v1,v10); v4=vxor(v4,v12) }
	{ v15=vxor(v3,v7); v20.w=vasl(v18.w,r2); v10.b=vlut32(v20.b,v25.b,r1):nomatch; v12=vmem(r8++#1) }
	{ v1=vand(v15,v29); v5.ub=vlsr(v5.ub,r3); v15.b=vlut32(v1.b,v25.b,r0):nomatch; v13=vand(v20,v27) }
	{ v18=vxor(v7,v1); v4.uw=vrotr(v18.uw,v30.uw); v7.ub=vlsr(v4.ub,r3); v20=vand(v20,v28) }
	{ v11.b=vlut32(v5.b,v25.b,r2):nomatch; v5.w=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v15=vand(v4,v27) }
	{ v1.sf=v9.w; v3=vxor(v3,v1); v4=vxor(v18,v20); v16=vand(v4,v28) }
	{ v5.w+=vrmpy(v10.b,v22.b); v22.tmp=vmem(r11++#1); v10=vxor(v18,v13); v14=vxor(v3,v16) }
	{ v1.qf32=vmpy(v1.sf,v22.sf); v22.tmp=vmem(r12++#1); v3.b=vlut32(v7.b,v25.b,r3):nomatch; v7=vxor(v3,v15) }
	{ v5.w+=vrmpy(v11.b,v22.b); v22.tmp=vmem(r11++#1); v4.ub=vlsr(v4.ub,r3); v10.b=vlut32(v10.b,v25.b,r0):nomatch }
	{ v0.qf32=vadd(v0.qf32,v1.qf32); v5.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v1.ub=vlsr(v14.ub,r3) }
	{ v7.b=vlut32(v7.b,v25.b,r1):nomatch; v5.w+=vrmpy(v10.b,v22.b); v22.tmp=vmem(r11++#1); v10.uw=vlsr(v2.uw,r6) }
	{ v4.b=vlut32(v4.b,v25.b,r2):nomatch; v10=vand(v10,v26); v3.uw=vlsr(v12.uw,r2); v8=vand(v12,v28) }
	{ v1.b=vlut32(v1.b,v25.b,r3):nomatch; v5.w+=vrmpy(v7.b,v22.b); v22.tmp=vmem(r11++#1); v7=vand(v12,v27) }
	{ v5.w+=vrmpy(v4.b,v22.b); v22.tmp=vmem(r11++#1); v4.b=vlut32(v19.b,v24.b,#0); v14=vand(v3,v27) }
	{ v5.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1.b=vlut32(v19.b,v24.b,#1); v3=vand(v3,v28) }
	{ v5.w+=vmpyie(v5.w,v10.h); v1=vor(v4,v1); v4.b=vlut32(v19.b,v24.b,#2) }
	{ v9=vor(v1,v4); v1.b=vlut32(v21.b,v24.b,#1); v4.w=vasl(v12.w,r2) }
	{ v9.b|=vlut32(v19.b,v24.b,#3); v4=vand(v4,v27); v10=vand(v4,v28) }
	{ v9.b|=vlut32(v19.b,v23.b,#4) }
	{ v9.b|=vlut32(v19.b,v23.b,#5) }
	{ v6.sf=v5.w; v5.b=vlut32(v21.b,v24.b,#0) }
	{ v9.b|=vlut32(v19.b,v23.b,#6); v1=vor(v5,v1) }
	{ v6.qf32=vmpy(v6.sf,v22.sf); v22.tmp=vmem(r12++#1); v12.b=vlut32(v21.b,v24.b,#2); v5.uw=vrotr(v12.uw,v30.uw) }
	{ v9.b|=vlut32(v19.b,v23.b,#7); v1=vor(v1,v12); v12=vand(v5,v28) }
	{ v5=vxor(v9,v19); v1.b|=vlut32(v21.b,v24.b,#3); v11=vand(v5,v27) }
	{ v5=vand(v5,v29); v1.b|=vlut32(v21.b,v23.b,#4); v15=vmem(r8++#1) }
	{ v5=vxor(v19,v5); v9=vxor(v9,v5); v1.b|=vlut32(v21.b,v23.b,#5) }
	{ v1.b|=vlut32(v21.b,v23.b,#6); v5=vxor(v5,v7); v7=vxor(v5,v8) }
	{ v1.b|=vlut32(v21.b,v23.b,#7); v14=vxor(v9,v14); v3=vxor(v9,v3) }
	{ v0.qf32=vadd(v0.qf32,v6.qf32); v6=vxor(v1,v21); v7.ub=vlsr(v7.ub,r3); v9=vmem(r8++#1) }
	{ v3=vand(v6,v29); v5.b=vlut32(v5.b,v25.b,r0):nomatch; v6.ub=vlsr(v3.ub,r3); v8=vmem(r8++#1) }
	{ v1=vxor(v21,v3); v19=vxor(v1,v3); v3.b=vlut32(v14.b,v25.b,r1):nomatch; v14.uw=vlsr(v2.uw,r7) }
	{ v5.b=vlut32(v7.b,v25.b,r2):nomatch; v7.w=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v10=vxor(v1,v10) }
	{ v1.b=vlut32(v6.b,v25.b,r3):nomatch; v7.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v3=vxor(v1,v4) }
	{ v7.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v5=vxor(v19,v11); v18=vxor(v19,v12) }
	{ v7.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1.ub=vlsr(v10.ub,r3); v19.b=vlut32(v3.b,v25.b,r0):nomatch }
	{ v5.ub=vlsr(v18.ub,r3); v14.b=vlut32(v5.b,v25.b,r1):nomatch; v18=vand(v14,v26); v3=vand(v8,v28) }
	{ v1.b=vlut32(v1.b,v25.b,r2):nomatch; v7.w+=vrmpy(v19.b,v22.b); v22.tmp=vmem(r11++#1); v19.uw=vlsr(v8.uw,r2) }
	{ v20.b=vlut32(v5.b,v25.b,r3):nomatch; v7.w+=vrmpy(v14.b,v22.b); v22.tmp=vmem(r11++#1); v5=vand(v8,v27) }
	{ v7.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1.b=vlut32(v15.b,v24.b,#0); v14=vand(v19,v27) }
	{ v7.w+=vrmpy(v20.b,v22.b); v22.tmp=vmem(r11++#1); v19.b=vlut32(v15.b,v24.b,#2); v20=vand(v19,v28) }
	{ v7.w+=vmpyie(v7.w,v18.h); v18.b=vlut32(v15.b,v24.b,#1); v10.w=vasl(v8.w,r2) }
	{ v1=vor(v1,v18); v8.b=vlut32(v9.b,v24.b,#0); v18.uw=vrotr(v8.uw,v30.uw); v11=vand(v10,v28) }
	{ v1.sf=v7.w; v7=vor(v1,v19); v10.b=vlut32(v9.b,v24.b,#1); v16=vand(v10,v27) }
	{ v7.b|=vlut32(v15.b,v24.b,#3); v8=vor(v8,v10); v10=vand(v18,v27) }
	{ v1.qf32=vmpy(v1.sf,v22.sf); v22.tmp=vmem(r12++#1); v7.b|=vlut32(v15.b,v23.b,#4) }
	{ v7.b|=vlut32(v15.b,v23.b,#5); v18=vand(v18,v28) }
	{ v0.qf32=vadd(v0.qf32,v1.qf32); v1.b=vlut32(v9.b,v24.b,#2) }
	{ v7.b|=vlut32(v15.b,v23.b,#6); v1=vor(v8,v1) }
	{ v7.b|=vlut32(v15.b,v23.b,#7); v8=vmem(r8++#1) }
	{ v19=vxor(v7,v15); v1.b|=vlut32(v9.b,v24.b,#3); v12=vmem(r8++#1) }
	{ v19=vand(v19,v29); v1.b|=vlut32(v9.b,v23.b,#4); v4=vmem(r8++#1) }
	{ v7=vxor(v15,v19); v15=vxor(v7,v19); v1.b|=vlut32(v9.b,v23.b,#5) }
	{ v1.b|=vlut32(v9.b,v23.b,#6); v5=vxor(v7,v5); v14=vxor(v15,v14) }
	{ v1.b|=vlut32(v9.b,v23.b,#7); v3=vxor(v7,v3); v7=vxor(v15,v20) }
	{ v5=vxor(v1,v9); v15.b=vlut32(v5.b,v25.b,r0):nomatch; v20.uw=vlsr(v2.uw,r15); v17=vand(v4,v27) }
	{ v3=vand(v5,v29); v5.ub=vlsr(v3.ub,r3); v14.b=vlut32(v14.b,v25.b,r1):nomatch; v20=vand(v20,v26) }
	{ v1=vxor(v9,v3); v3=vxor(v1,v3); v7.ub=vlsr(v7.ub,r3); v9.b=vlut32(v8.b,v24.b,#0) }
	{ v5.b=vlut32(v5.b,v25.b,r2):nomatch; v11.w=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v15=vxor(v1,v11) }
	{ v1.b=vlut32(v7.b,v25.b,r3):nomatch; v19=vxor(v1,v16); v3=vxor(v3,v10); v7=vxor(v3,v18) }
	{ v11.w+=vrmpy(v14.b,v22.b); v22.tmp=vmem(r11++#1); v14.ub=vlsr(v15.ub,r3); v15.b=vlut32(v8.b,v24.b,#1) }
	{ v11.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v5.b=vlut32(v19.b,v25.b,r0):nomatch; v7.ub=vlsr(v7.ub,r3) }
	{ v11.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v15.b=vlut32(v3.b,v25.b,r1):nomatch; v1=vor(v9,v15) }
	{ v5.b=vlut32(v14.b,v25.b,r2):nomatch; v11.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v14.uw=vlsr(v4.uw,r2) }
	{ v7.b=vlut32(v7.b,v25.b,r3):nomatch; v11.w+=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v15=vand(v14,v27) }
	{ v11.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v5.b=vlut32(v8.b,v24.b,#2); v3=vand(v4,v28) }
	{ v11.w+=vrmpy(v7.b,v22.b); v22.tmp=vmem(r11++#1); v1=vor(v1,v5); v5.b=vlut32(v12.b,v24.b,#1) }
	{ v11.w+=vmpyie(v11.w,v20.h); v1.b|=vlut32(v8.b,v24.b,#3) }
	{ v1.b|=vlut32(v8.b,v23.b,#4); v21=vand(v14,v28) }
	{ v11.sf=v11.w; v14.b=vlut32(v12.b,v24.b,#0) }
	{ v5=vor(v14,v5); v14.b=vlut32(v12.b,v24.b,#2); v20.w=vasl(v4.w,r2) }
	{ v11.qf32=vmpy(v11.sf,v22.sf); v22.tmp=vmem(r12++#1); v1.b|=vlut32(v8.b,v23.b,#5) }
	{ v1.b|=vlut32(v8.b,v23.b,#6); v5=vor(v5,v14); v14=vand(v20,v28) }
	{ v4.qf32=vadd(v0.qf32,v11.qf32); v0.uw=vrotr(v4.uw,v30.uw); v11=vand(v20,v27) }
	{ v1.b|=vlut32(v8.b,v23.b,#7); v0=vand(v0,v27); v20=vand(v0,v28) }
	{ v7=vxor(v1,v8); v5.b|=vlut32(v12.b,v24.b,#3) }
	{ v7=vand(v7,v29); v5.b|=vlut32(v12.b,v23.b,#4) }
	{ v8=vxor(v8,v7); v1=vxor(v1,v7); v5.b|=vlut32(v12.b,v23.b,#5) }
	{ v5.b|=vlut32(v12.b,v23.b,#6); v3=vxor(v8,v17); v8=vxor(v8,v3) }
	{ v5.b|=vlut32(v12.b,v23.b,#7); v1=vxor(v1,v15); v15=vxor(v1,v21) }
	{ v3=vxor(v5,v12); v8.ub=vlsr(v8.ub,r3); v21.b=vlut32(v3.b,v25.b,r0):nomatch }
	{ v1=vand(v3,v29); v3.ub=vlsr(v15.ub,r3); v19.b=vlut32(v1.b,v25.b,r1):nomatch }
	{ v8=vxor(v12,v1); v12.b=vlut32(v8.b,v25.b,r2):nomatch; v21.w=vrmpy(v21.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v7=vxor(v5,v1); v1.b=vlut32(v3.b,v25.b,r3):nomatch; v3=vxor(v8,v11); v5=vxor(v8,v14) }
	{ v21.w+=vrmpy(v19.b,v22.b); v22.tmp=vmem(r11++#1); v0=vxor(v7,v0); v7=vxor(v7,v20) }
	{ v21.w+=vrmpy(v12.b,v22.b); v22.tmp=vmem(r11++#1); v3.ub=vlsr(v5.ub,r3); v5.b=vlut32(v3.b,v25.b,r0):nomatch }
	{ v21.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v0.ub=vlsr(v7.ub,r3); v1.b=vlut32(v0.b,v25.b,r1):nomatch }
	{ v2.b=vlut32(v3.b,v25.b,r2):nomatch; v21.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v3.uw=vrotr(v2.uw,v30.uw) }
	{ v0.b=vlut32(v0.b,v25.b,r3):nomatch; v21.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1=vand(v3,v26) }
	{ v21.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v21.w+=vrmpy(v0.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v21.w+=vmpyie(v21.w,v1.h); r11=add(r11,#1024); v13=vmemu(r10+#0) }
	{ r10=add(r10,#64) }
	{ v13.sf=v21.w; v1:0.qf32=vmpy(v13.hf,v22.hf); v22.tmp=vmem(r28+#1) }
	{ v12=vand(q3,v0); v0=vand(q3,v1) }
	{ v13.qf32=vmpy(v13.sf,v22.sf); v22.tmp=vmem(r12++#1) }
	{ r12=add(r12,r13); v0=vror(v0,r14) }
	{ v0.qf32=vadd(v4.qf32,v13.qf32); v4=vor(v12,v0) }
	{ nop }
	{ v0.qf32=vmpy(v0.qf32,v4.qf32) }
	{ v1=vmem(r8++#1) }
	{ v31.qf32=vadd(v31.qf32,v0.qf32); v0=vmem(r8++#1) }:endloop0
	{ v31.sf=v31.qf32 }
	{ vmem(r28+#0)=v31 }
	{ jumpr r31 }
	.size g750_loop,.-g750_loop
