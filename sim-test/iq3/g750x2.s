/* made by emit.py: g750, 255 packets per block of 8 tiles */
	.text
	.globl g750x2_loop
	.type g750x2_loop,@function
	.p2align 5
g750x2_loop:
	{ allocframe(#8) }
	{ memd(r29+#0)=r17:16 }
	{ r16=memw(r5+#896) }
	{ r16=add(r3,r16) }
	{ r17=add(r16,##8192) }
	{ r8=r0; r9=r1; r10=r2; r11=r3 }
	{ r12=add(r3,##8192); r13=##8192 }
	{ r28=r5; loop0(1f,r4) }
	{ r14=#64; r15=#24; r0=#8; r1=#1 }
	{ r2=#2; r3=#3; r4=#4; r5=#12 }
	{ r6=#16; r7=#20; q3=vsetq(r14) }
	{ v31=vxor(v31,v31) }
	{ v30=vxor(v30,v30) }
	{ v29=vmem(r28++#1) }
	{ v28=vmem(r28++#1) }
	{ v27=vmem(r28++#1) }
	{ v26=vmem(r28++#1) }
	{ v25=vmem(r28++#1) }
	{ v24=vmem(r28++#1) }
	{ v23=vmem(r28++#1) }
	{ v0=vmem(r8++#1) }
	{ v1=vmem(r8++#1) }
	{ v2=vmem(r8++#1); v3.b=vlut32(v0.b,v24.b,#0) }
	.p2align 5
1:
	{ v4=vmem(r9++#1); v5.b=vlut32(v0.b,v24.b,#2); v6=vand(v2,v26); v7=vand(v2,v27) }
	{ v8.b=vlut32(v0.b,v24.b,#1); v9.uw=vlsr(v2.uw,r2); v10=vand(v4,v22); v22.tmp=vmem(r28+#4) }
	{ v3=vor(v3,v8); v8.b=vlut32(v1.b,v24.b,#0); v9=vand(v9,v26); v11=vand(v9,v27) }
	{ v3=vor(v3,v5); v5.b=vlut32(v1.b,v24.b,#1); v12.w=vasl(v2.w,r2) }
	{ v3.b|=vlut32(v0.b,v24.b,#3); v5=vor(v8,v5); v8=vand(v12,v27) }
	{ v3.b|=vlut32(v0.b,v23.b,#4); v12=vand(v12,v26); v13=vmem(r8++#1) }
	{ v3.b|=vlut32(v0.b,v23.b,#5); v14=vmem(r8++#1) }
	{ v2.b=vlut32(v1.b,v24.b,#2); v15.uw=vrotr(v2.uw,v29.uw); v16=vmem(r8++#1) }
	{ v3.b|=vlut32(v0.b,v23.b,#6); v2=vor(v5,v2); v5=vand(v15,v26) }
	{ v2.b|=vlut32(v1.b,v24.b,#3); v15=vand(v15,v27); v17=vand(v16,v26) }
	{ v3.b|=vlut32(v0.b,v23.b,#7); v18=vand(v16,v27) }
	{ v19=vxor(v3,v0); v2.b|=vlut32(v1.b,v23.b,#4) }
	{ v19=vand(v19,v28); v2.b|=vlut32(v1.b,v23.b,#5) }
	{ v0=vxor(v0,v19); v3=vxor(v3,v19); v2.b|=vlut32(v1.b,v23.b,#6) }
	{ v2.b|=vlut32(v1.b,v23.b,#7); v0=vxor(v0,v6); v6=vxor(v0,v7) }
	{ v3=vxor(v2,v1); v9=vxor(v3,v9); v11=vxor(v3,v11); v7.b=vlut32(v13.b,v24.b,#0) }
	{ v0=vand(v3,v28); v3.ub=vlsr(v6.ub,r3); v6.b=vlut32(v0.b,v25.b,r0):nomatch }
	{ v0=vxor(v1,v0); v1=vxor(v2,v0); v2.ub=vlsr(v11.ub,r3); v9.b=vlut32(v9.b,v25.b,r1):nomatch }
	{ v3.b=vlut32(v3.b,v25.b,r2):nomatch; v12.w=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1); v11=vxor(v0,v12) }
	{ v0.w=vrmpy(v6.b,v22.b); v22.tmp=vmem(r16++#1); v6=vxor(v0,v8); v8=vxor(v1,v15) }
	{ v1.b=vlut32(v2.b,v25.b,r3):nomatch; v12.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r11++#1); v2=vxor(v1,v5) }
	{ v0.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r16++#1); v6.ub=vlsr(v6.ub,r3); v9.b=vlut32(v11.b,v25.b,r0):nomatch }
	{ v0.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r16++#1); v2.ub=vlsr(v8.ub,r3); v8.b=vlut32(v2.b,v25.b,r1):nomatch }
	{ v0.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r16++#1); v6.b=vlut32(v6.b,v25.b,r2):nomatch; v11.uw=vlsr(v16.uw,r2) }
	{ v12.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v2.b=vlut32(v2.b,v25.b,r3):nomatch; v5=vand(v11,v27) }
	{ v12.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v1.b=vlut32(v13.b,v24.b,#1); v11=vand(v11,v26) }
	{ v12.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r11++#1); v1=vor(v7,v1); v7.b=vlut32(v13.b,v24.b,#2) }
	{ v0.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r16++#1); v1=vor(v1,v7); v7.b=vlut32(v14.b,v24.b,#0) }
	{ v12.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r11++#1); v1.b|=vlut32(v13.b,v24.b,#3) }
	{ v12.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1); v1.b|=vlut32(v13.b,v23.b,#4) }
	{ v0.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r16++#1); v1.b|=vlut32(v13.b,v23.b,#5) }
	{ v0.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r16++#1); v6.b=vlut32(v14.b,v24.b,#1); v8.w=vasl(v16.w,r2) }
	{ v0.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r16++#1); v6=vor(v7,v6); v7.b=vlut32(v14.b,v24.b,#2) }
	{ v12.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r11++#1); v1.b|=vlut32(v13.b,v23.b,#6); v2=vor(v6,v7) }
	{ v2.b|=vlut32(v14.b,v24.b,#3); v8=vand(v8,v26); v6=vand(v8,v27) }
	{ v12.w+=vmpyie(v12.w,v10.h); v1.b|=vlut32(v13.b,v23.b,#7) }
	{ v7=vxor(v1,v13); v2.b|=vlut32(v14.b,v23.b,#4); v9=vmem(r8++#1) }
	{ v7=vand(v7,v28); v2.b|=vlut32(v14.b,v23.b,#5); v3=vmem(r8++#1) }
	{ v1=vxor(v13,v7); v7=vxor(v1,v7); v2.b|=vlut32(v14.b,v23.b,#6) }
	{ v2.b|=vlut32(v14.b,v23.b,#7); v5=vxor(v1,v18); v18=vxor(v7,v5) }
	{ v1=vxor(v2,v14); v7.uw=vrotr(v16.uw,v29.uw); v11=vxor(v1,v17); v16=vxor(v7,v11) }
	{ v1=vand(v1,v28); v5.ub=vlsr(v5.ub,r3); v18.ub=vlsr(v18.ub,r3); v15=vand(v7,v26) }
	{ v19=vxor(v14,v1); v1=vxor(v2,v1); v2.b=vlut32(v11.b,v25.b,r0):nomatch; v7=vand(v7,v27) }
	{ v6.b=vlut32(v16.b,v25.b,r1):nomatch; v7=vxor(v19,v8); v8=vxor(v19,v6); v16=vxor(v1,v7) }
	{ v1.b=vlut32(v5.b,v25.b,r2):nomatch; v5.w=vrmpy(v2.b,v22.b); v22.tmp=vmem(r11++#1); v15=vxor(v1,v15) }
	{ v2.w=vrmpy(v2.b,v22.b); v22.tmp=vmem(r16++#1); v7.ub=vlsr(v8.ub,r3); v8.b=vlut32(v7.b,v25.b,r0):nomatch }
	{ v16.b=vlut32(v18.b,v25.b,r3):nomatch; v5.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1); v18.ub=vlsr(v16.ub,r3) }
	{ v7.sf=v12.w; v5.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v12.b=vlut32(v7.b,v25.b,r2):nomatch }
	{ v2.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r16++#1); v15.b=vlut32(v15.b,v25.b,r1):nomatch; v6.uw=vlsr(v4.uw,r4) }
	{ v2.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r16++#1); v19.b=vlut32(v18.b,v25.b,r3):nomatch; v1.uw=vlsr(v4.uw,r0) }
	{ v5.w+=vrmpy(v16.b,v22.b); v22.tmp=vmem(r11++#1); v21.b=vlut32(v9.b,v24.b,#0) }
	{ v2.w+=vrmpy(v16.b,v22.b); v22.tmp=vmem(r16++#1); v16.b=vlut32(v9.b,v24.b,#1) }
	{ v2.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r16++#1); v16=vor(v21,v16); v21.b=vlut32(v9.b,v24.b,#2) }
	{ v5.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r11++#1); v8=vor(v16,v21); v16.b=vlut32(v3.b,v24.b,#1) }
	{ v5.w+=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v8.b|=vlut32(v9.b,v24.b,#3) }
	{ v5.w+=vrmpy(v12.b,v22.b); v22.tmp=vmem(r11++#1); v8.b|=vlut32(v9.b,v23.b,#4) }
	{ v2.w+=vrmpy(v15.b,v22.b); v22.tmp=vmem(r16++#1); v15.b=vlut32(v3.b,v24.b,#0) }
	{ v2.w+=vrmpy(v12.b,v22.b); v22.tmp=vmem(r16++#1); v8.b|=vlut32(v9.b,v23.b,#5); v12=vor(v15,v16) }
	{ v5.w+=vrmpy(v19.b,v22.b); v22.tmp=vmem(r11++#1); v8.b|=vlut32(v9.b,v23.b,#6) }
	{ v2.w+=vrmpy(v19.b,v22.b); v22.tmp=vmem(r16++#1); v19.b=vlut32(v3.b,v24.b,#2) }
	{ v0.w+=vmpyie(v0.w,v10.h); v10=vmem(r8++#1); v12=vor(v12,v19) }
	{ v7.qf32=vmpy(v7.sf,v22.sf); v22.tmp=vmem(r12++#1); v8.b|=vlut32(v9.b,v23.b,#7) }
	{ v17.sf=v0.w; v0=vxor(v8,v9); v19.uw=vlsr(v10.uw,r2); v15=vand(v10,v26) }
	{ v0=vand(v0,v28); v12.b|=vlut32(v3.b,v24.b,#3); v13=vand(v10,v27) }
	{ v17.qf32=vmpy(v17.sf,v22.sf); v22.tmp=vmem(r17++#1); v12.b|=vlut32(v3.b,v23.b,#4) }
	{ v9=vxor(v9,v0); v12.b|=vlut32(v3.b,v23.b,#5); v16=vand(v19,v27) }
	{ v12.b|=vlut32(v3.b,v23.b,#6); v15=vxor(v9,v15); v19=vand(v19,v26) }
	{ v0=vxor(v8,v0); v12.b|=vlut32(v3.b,v23.b,#7); v8=vxor(v9,v13) }
	{ v0=vxor(v12,v3); v15.b=vlut32(v15.b,v25.b,r0):nomatch; v16=vxor(v0,v19); v19=vxor(v0,v16) }
	{ v0=vand(v0,v28); v8.uw=vrotr(v10.uw,v29.uw); v9.ub=vlsr(v8.ub,r3); v13=vmem(r8++#1) }
	{ v16.ub=vlsr(v19.ub,r3); v19.b=vlut32(v16.b,v25.b,r1):nomatch; v21.w=vrmpy(v15.b,v22.b); v22.tmp=vmem(r16++#1) }
	{ v3=vxor(v3,v0); v8.w=vasl(v10.w,r2); v10=vand(v8,v26); v18=vand(v8,v27) }
	{ v0=vxor(v12,v0); v11.b=vlut32(v9.b,v25.b,r2):nomatch; v20=vand(v8,v26); v8=vand(v8,v27) }
	{ v3.w=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v8=vxor(v3,v20); v15=vxor(v3,v8) }
	{ v21.w+=vrmpy(v19.b,v22.b); v22.tmp=vmem(r16++#1); v0=vxor(v0,v10); v10=vxor(v0,v18) }
	{ v15.b=vlut32(v16.b,v25.b,r3):nomatch; v3.w+=vrmpy(v19.b,v22.b); v22.tmp=vmem(r11++#1); v16.ub=vlsr(v15.ub,r3) }
	{ v3.w+=vrmpy(v11.b,v22.b); v22.tmp=vmem(r11++#1); v8.b=vlut32(v8.b,v25.b,r0):nomatch; v10.ub=vlsr(v10.ub,r3) }
	{ v21.w+=vrmpy(v11.b,v22.b); v22.tmp=vmem(r16++#1); v0.b=vlut32(v0.b,v25.b,r1):nomatch; v11.uw=vlsr(v4.uw,r5) }
	{ v19=vand(v6,v22); v22.tmp=vmem(r28+#4); v6.b=vlut32(v16.b,v25.b,r2):nomatch }
	{ v21.w+=vrmpy(v15.b,v22.b); v22.tmp=vmem(r16++#1); v14.b=vlut32(v10.b,v25.b,r3):nomatch }
	{ v21.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r16++#1); v10.b=vlut32(v13.b,v24.b,#0) }
	{ v2.w+=vmpyie(v2.w,v19.h); v16=vmem(r8++#1); v18.b=vlut32(v13.b,v24.b,#2) }
	{ v3.w+=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v15.b=vlut32(v13.b,v24.b,#1) }
	{ v2.sf=v2.w; v21.w+=vrmpy(v0.b,v22.b); v22.tmp=vmem(r16++#1); v10=vor(v10,v15) }
	{ v3.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r11++#1); v8=vor(v10,v18); v10.b=vlut32(v16.b,v24.b,#1) }
	{ v3.w+=vrmpy(v0.b,v22.b); v22.tmp=vmem(r11++#1); v8.b|=vlut32(v13.b,v24.b,#3) }
	{ v5.w+=vmpyie(v5.w,v19.h); v8.b|=vlut32(v13.b,v23.b,#4) }
	{ v21.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r16++#1); v8.b|=vlut32(v13.b,v23.b,#5) }
	{ v5.sf=v5.w; v3.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1); v6.b=vlut32(v16.b,v24.b,#0) }
	{ v21.w+=vrmpy(v14.b,v22.b); v22.tmp=vmem(r16++#1); v8.b|=vlut32(v13.b,v23.b,#6); v6=vor(v6,v10) }
	{ v3.w+=vrmpy(v14.b,v22.b); v22.tmp=vmem(r11++#1); v14.b=vlut32(v16.b,v24.b,#2) }
	{ v2.qf32=vmpy(v2.sf,v22.sf); v22.tmp=vmem(r17++#1); v6=vor(v6,v14) }
	{ v5.qf32=vmpy(v5.sf,v22.sf); v22.tmp=vmem(r12++#1); v8.b|=vlut32(v13.b,v23.b,#7) }
	{ v2.qf32=vadd(v17.qf32,v2.qf32); v17=vmem(r8++#1); v14=vxor(v8,v13) }
	{ v5.qf32=vadd(v7.qf32,v5.qf32); v7=vand(v14,v28); v14=vand(v17,v26); v10=vand(v17,v27) }
	{ v1=vand(v1,v22); v22.tmp=vmem(r28+#4); v13=vxor(v13,v7); v6.b|=vlut32(v16.b,v24.b,#3) }
	{ v6.b|=vlut32(v16.b,v23.b,#4); v10=vxor(v13,v14); v0=vxor(v13,v10) }
	{ v7=vxor(v8,v7); v6.b|=vlut32(v16.b,v23.b,#5); v9=vand(v11,v22); v22.tmp=vmem(r28+#4) }
	{ v3.w+=vmpyie(v3.w,v1.h); v6.b|=vlut32(v16.b,v23.b,#6) }
	{ v21.w+=vmpyie(v21.w,v1.h); v1.uw=vlsr(v17.uw,r2); v10.b=vlut32(v10.b,v25.b,r0):nomatch }
	{ v6.b|=vlut32(v16.b,v23.b,#7); v1=vand(v1,v26); v8=vand(v1,v27) }
	{ v0=vxor(v6,v16); v1.ub=vlsr(v0.ub,r3); v7=vxor(v7,v1); v8=vxor(v7,v8) }
	{ v0=vand(v0,v28); v17.w=vasl(v17.w,r2); v11.uw=vrotr(v17.uw,v29.uw); v13=vmem(r8++#1) }
	{ v7=vxor(v16,v0); v20.ub=vlsr(v8.ub,r3); v8.b=vlut32(v7.b,v25.b,r1):nomatch; v16=vand(v17,v27) }
	{ v1.sf=v21.w; v21.b=vlut32(v1.b,v25.b,r2):nomatch; v14.w=vrmpy(v10.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v0.sf=v3.w; v3=vxor(v6,v0); v6=vand(v17,v26); v17=vand(v11,v26) }
	{ v14.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r11++#1); v16=vxor(v7,v16); v17=vxor(v3,v17) }
	{ v6.w=vrmpy(v10.b,v22.b); v22.tmp=vmem(r16++#1); v7=vxor(v7,v6); v10=vand(v11,v27) }
	{ v3.b=vlut32(v20.b,v25.b,r3):nomatch; v6.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r16++#1); v8=vxor(v3,v10) }
	{ v1.qf32=vmpy(v1.sf,v22.sf); v22.tmp=vmem(r17++#1); v7.ub=vlsr(v16.ub,r3); v16.b=vlut32(v7.b,v25.b,r0):nomatch }
	{ v0.qf32=vmpy(v0.sf,v22.sf); v22.tmp=vmem(r12++#1); v8.ub=vlsr(v8.ub,r3); v17.b=vlut32(v17.b,v25.b,r1):nomatch }
	{ v1.qf32=vadd(v2.qf32,v1.qf32); v14.w+=vrmpy(v21.b,v22.b); v22.tmp=vmem(r11++#1); v2.b=vlut32(v7.b,v25.b,r2):nomatch }
	{ v0.qf32=vadd(v5.qf32,v0.qf32); v6.w+=vrmpy(v21.b,v22.b); v22.tmp=vmem(r16++#1); v5.b=vlut32(v8.b,v25.b,r3):nomatch }
	{ v6.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r16++#1); v8.b=vlut32(v13.b,v24.b,#0); v21.uw=vlsr(v4.uw,r6) }
	{ v14.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v10.b=vlut32(v13.b,v24.b,#1) }
	{ v6.w+=vrmpy(v16.b,v22.b); v22.tmp=vmem(r16++#1); v8=vor(v8,v10); v10.b=vlut32(v13.b,v24.b,#2) }
	{ v14.w+=vrmpy(v16.b,v22.b); v22.tmp=vmem(r11++#1); v8=vor(v8,v10) }
	{ v14.w+=vrmpy(v17.b,v22.b); v22.tmp=vmem(r11++#1); v8.b|=vlut32(v13.b,v24.b,#3) }
	{ v6.w+=vrmpy(v17.b,v22.b); v22.tmp=vmem(r16++#1); v8.b|=vlut32(v13.b,v23.b,#4) }
	{ v14.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r11++#1); v8.b|=vlut32(v13.b,v23.b,#5) }
	{ v6.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r16++#1); v8.b|=vlut32(v13.b,v23.b,#6) }
	{ v6.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r16++#1); v8.b|=vlut32(v13.b,v23.b,#7) }
	{ v14.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v7=vxor(v8,v13) }
	{ v6.w+=vmpyie(v6.w,v9.h); v16=vmem(r8++#1); v7=vand(v7,v28) }
	{ v14.w+=vmpyie(v14.w,v9.h); v9=vmem(r8++#1); v13=vxor(v13,v7) }
	{ v6.sf=v6.w; v7=vxor(v8,v7); v8.b=vlut32(v16.b,v24.b,#0); v5=vand(v9,v26) }
	{ v5.sf=v14.w; v14.b=vlut32(v16.b,v24.b,#1); v2=vxor(v13,v5); v17=vand(v9,v27) }
	{ v8=vor(v8,v14); v13.b=vlut32(v16.b,v24.b,#2); v14.uw=vlsr(v9.uw,r2); v17=vxor(v13,v17) }
	{ v6.qf32=vmpy(v6.sf,v22.sf); v22.tmp=vmem(r17++#1); v8=vor(v8,v13); v3=vand(v14,v27) }
	{ v5.qf32=vmpy(v5.sf,v22.sf); v22.tmp=vmem(r12++#1); v8.b|=vlut32(v16.b,v24.b,#3) }
	{ v8.b|=vlut32(v16.b,v23.b,#4); v3=vand(v14,v26); v14=vxor(v7,v3) }
	{ v8.b|=vlut32(v16.b,v23.b,#5); v3=vxor(v7,v3); v7=vand(v21,v22); v22.tmp=vmem(r28+#4) }
	{ v8.b|=vlut32(v16.b,v23.b,#6); v21=vmem(r8++#1) }
	{ v8.b|=vlut32(v16.b,v23.b,#7); v13=vmem(r8++#1) }
	{ v1.qf32=vadd(v1.qf32,v6.qf32); v2=vxor(v8,v16); v6.b=vlut32(v2.b,v25.b,r0):nomatch; v10=vmem(r8++#1) }
	{ v0.qf32=vadd(v0.qf32,v5.qf32); v2=vand(v2,v28); v5.ub=vlsr(v17.ub,r3); v17=vand(v10,v26) }
	{ v3.w=vasl(v9.w,r2); v18.b=vlut32(v3.b,v25.b,r1):nomatch; v20.w=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v3.uw=vrotr(v9.uw,v29.uw); v9.ub=vlsr(v14.ub,r3); v14=vand(v3,v26); v11=vand(v3,v27) }
	{ v2=vxor(v16,v2); v3=vxor(v8,v2); v8=vand(v3,v26); v16=vand(v3,v27) }
	{ v2.w=vrmpy(v6.b,v22.b); v22.tmp=vmem(r16++#1); v6=vxor(v2,v14); v11=vxor(v2,v11) }
	{ v5.b=vlut32(v5.b,v25.b,r2):nomatch; v2.w+=vrmpy(v18.b,v22.b); v22.tmp=vmem(r16++#1); v8=vxor(v3,v8) }
	{ v3.b=vlut32(v9.b,v25.b,r3):nomatch; v20.w+=vrmpy(v18.b,v22.b); v22.tmp=vmem(r11++#1); v9=vxor(v3,v16) }
	{ v2.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r16++#1); v6.ub=vlsr(v11.ub,r3); v19.b=vlut32(v6.b,v25.b,r0):nomatch }
	{ v20.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v5.ub=vlsr(v9.ub,r3); v8.b=vlut32(v8.b,v25.b,r1):nomatch }
	{ v2.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r16++#1); v14.b=vlut32(v6.b,v25.b,r2):nomatch; v16.uw=vlsr(v10.uw,r2) }
	{ v20.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v3.b=vlut32(v5.b,v25.b,r3):nomatch; v5=vand(v16,v27) }
	{ v20.w+=vrmpy(v19.b,v22.b); v22.tmp=vmem(r11++#1); v6.b=vlut32(v21.b,v24.b,#1); v9=vand(v10,v27) }
	{ v2.w+=vrmpy(v19.b,v22.b); v22.tmp=vmem(r16++#1); v16.b=vlut32(v21.b,v24.b,#0); v19=vand(v16,v26) }
	{ v2.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r16++#1); v6=vor(v16,v6); v16.b=vlut32(v21.b,v24.b,#2) }
	{ v20.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r11++#1); v6=vor(v6,v16); v8.b=vlut32(v13.b,v24.b,#0) }
	{ v2.w+=vrmpy(v14.b,v22.b); v22.tmp=vmem(r16++#1); v6.b|=vlut32(v21.b,v24.b,#3) }
	{ v20.w+=vrmpy(v14.b,v22.b); v22.tmp=vmem(r11++#1); v6.b|=vlut32(v21.b,v23.b,#4) }
	{ v20.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v14.b=vlut32(v13.b,v24.b,#1); v16.w=vasl(v10.w,r2) }
	{ v2.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r16++#1); v3=vor(v8,v14); v8.b=vlut32(v13.b,v24.b,#2) }
	{ v2.w+=vmpyie(v2.w,v7.h); v3=vor(v3,v8); v8=vand(v16,v26) }
	{ v20.w+=vmpyie(v20.w,v7.h); v6.b|=vlut32(v21.b,v23.b,#5) }
	{ v2.sf=v2.w; v10.uw=vrotr(v10.uw,v29.uw); v16=vand(v16,v27) }
	{ v10.sf=v20.w; v20=vand(v10,v26); v7=vand(v10,v27); v14.uw=vlsr(v4.uw,r7) }
	{ v2.qf32=vmpy(v2.sf,v22.sf); v22.tmp=vmem(r17++#1); v6.b|=vlut32(v21.b,v23.b,#6) }
	{ v10.qf32=vmpy(v10.sf,v22.sf); v22.tmp=vmem(r12++#1); v6.b|=vlut32(v21.b,v23.b,#7) }
	{ v1.qf32=vadd(v1.qf32,v2.qf32); v2=vxor(v6,v21); v14=vand(v14,v22); v22.tmp=vmem(r28+#4) }
	{ v0.qf32=vadd(v0.qf32,v10.qf32); v2=vand(v2,v28) }
	{ v18=vxor(v21,v2); v2=vxor(v6,v2); v3.b|=vlut32(v13.b,v24.b,#3) }
	{ v3.b|=vlut32(v13.b,v23.b,#4); v9=vxor(v18,v17); v17=vxor(v18,v9) }
	{ v3.b|=vlut32(v13.b,v23.b,#5); v2=vxor(v2,v19); v5=vxor(v2,v5) }
	{ v3.b|=vlut32(v13.b,v23.b,#6); v19=vmem(r8++#1) }
	{ v3.b|=vlut32(v13.b,v23.b,#7); v18=vmem(r8++#1) }
	{ v9=vxor(v3,v13); v17.ub=vlsr(v17.ub,r3); v6.b=vlut32(v9.b,v25.b,r0):nomatch; v21=vmem(r8++#1) }
	{ v2=vand(v9,v28); v5.ub=vlsr(v5.ub,r3); v9.b=vlut32(v2.b,v25.b,r1):nomatch; v10=vand(v21,v26) }
	{ v2=vxor(v13,v2); v3=vxor(v3,v2); v13.b=vlut32(v17.b,v25.b,r2):nomatch; v17.uw=vlsr(v21.uw,r2) }
	{ v2.w=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1); v8=vxor(v2,v8); v16=vxor(v2,v16) }
	{ v20.b=vlut32(v5.b,v25.b,r3):nomatch; v5.w=vrmpy(v6.b,v22.b); v22.tmp=vmem(r16++#1); v6=vxor(v3,v20) }
	{ v5.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r16++#1); v11.ub=vlsr(v16.ub,r3); v8.b=vlut32(v8.b,v25.b,r0):nomatch }
	{ v5.w+=vrmpy(v13.b,v22.b); v22.tmp=vmem(r16++#1); v3=vxor(v3,v7); v6.b=vlut32(v6.b,v25.b,r1):nomatch }
	{ v2.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r11++#1); v9.b=vlut32(v11.b,v25.b,r2):nomatch; v11=vand(v21,v27) }
	{ v2.w+=vrmpy(v13.b,v22.b); v22.tmp=vmem(r11++#1); v3.ub=vlsr(v3.ub,r3); v13.b=vlut32(v19.b,v24.b,#1) }
	{ v5.w+=vrmpy(v20.b,v22.b); v22.tmp=vmem(r16++#1); v7.b=vlut32(v19.b,v24.b,#0); v15=vand(v17,v27) }
	{ v2.w+=vrmpy(v20.b,v22.b); v22.tmp=vmem(r11++#1); v3.b=vlut32(v3.b,v25.b,r3):nomatch; v7=vor(v7,v13) }
	{ v5.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r16++#1); v17.b=vlut32(v19.b,v24.b,#2); v13=vand(v17,v26) }
	{ v5.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r16++#1); v7=vor(v7,v17); v20.b=vlut32(v18.b,v24.b,#1) }
	{ v2.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r11++#1); v7.b|=vlut32(v19.b,v24.b,#3) }
	{ v5.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r16++#1); v7.b|=vlut32(v19.b,v23.b,#4) }
	{ v2.w+=vrmpy(v6.b,v22.b); v22.tmp=vmem(r11++#1); v6.b=vlut32(v18.b,v24.b,#0); v8.uw=vrotr(v21.uw,v29.uw) }
	{ v2.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r11++#1); v7.b|=vlut32(v19.b,v23.b,#5); v6=vor(v6,v20) }
	{ v2.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r11++#1); v21.b=vlut32(v18.b,v24.b,#2); v9.w=vasl(v21.w,r2) }
	{ v5.w+=vrmpy(v3.b,v22.b); v22.tmp=vmem(r16++#1); v7.b|=vlut32(v19.b,v23.b,#6); v3=vor(v6,v21) }
	{ v2.w+=vmpyie(v2.w,v14.h); v7.b|=vlut32(v19.b,v23.b,#7) }
	{ v5.w+=vmpyie(v5.w,v14.h); v3.b|=vlut32(v18.b,v24.b,#3) }
	{ v2.sf=v2.w; v9=vxor(v7,v19); v16=vand(v9,v26); v14=vand(v9,v27) }
	{ v5.sf=v5.w; v8=vand(v9,v28); v9=vand(v8,v26); v6=vand(v8,v27) }
	{ v2.qf32=vmpy(v2.sf,v22.sf); v22.tmp=vmem(r12++#1); v3.b|=vlut32(v18.b,v23.b,#4) }
	{ v5.qf32=vmpy(v5.sf,v22.sf); v22.tmp=vmem(r17++#1); v3.b|=vlut32(v18.b,v23.b,#5) }
	{ v0.qf32=vadd(v0.qf32,v2.qf32); v2=vxor(v19,v8); v7=vxor(v7,v8); v8.uw=vlsr(v4.uw,r15) }
	{ v1.qf32=vadd(v1.qf32,v5.qf32); v5=vxor(v2,v10); v2=vxor(v2,v11); v10=vxor(v7,v13) }
	{ v3.b|=vlut32(v18.b,v23.b,#6); v7=vxor(v7,v15); v8=vand(v8,v22); v22.tmp=vmem(r28+#4) }
	{ v3.b|=vlut32(v18.b,v23.b,#7) }
	{ v2=vxor(v3,v18); v5.ub=vlsr(v2.ub,r3); v15.b=vlut32(v5.b,v25.b,r0):nomatch; v11=vmem(r8++#1) }
	{ v2=vand(v2,v28); v7.ub=vlsr(v7.ub,r3); v10.b=vlut32(v10.b,v25.b,r1):nomatch; v13=vmem(r8++#1) }
	{ v2=vxor(v18,v2); v3=vxor(v3,v2); v5.b=vlut32(v5.b,v25.b,r2):nomatch; v18=vmem(r8++#1) }
	{ v2.b=vlut32(v7.b,v25.b,r3):nomatch; v7=vxor(v2,v16); v17=vxor(v2,v14); v6=vxor(v3,v6) }
	{ v3.w=vrmpy(v15.b,v22.b); v22.tmp=vmem(r16++#1); v9=vxor(v3,v9); v14.b=vlut32(v11.b,v24.b,#0) }
	{ v3.w+=vrmpy(v10.b,v22.b); v22.tmp=vmem(r16++#1); v7.ub=vlsr(v17.ub,r3); v17.b=vlut32(v7.b,v25.b,r0):nomatch }
	{ v6.w=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v9.ub=vlsr(v6.ub,r3); v15.b=vlut32(v9.b,v25.b,r1):nomatch }
	{ v6.w+=vrmpy(v10.b,v22.b); v22.tmp=vmem(r11++#1); v7.b=vlut32(v7.b,v25.b,r2):nomatch; v10=vand(v18,v27) }
	{ v6.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r11++#1); v9.b=vlut32(v9.b,v25.b,r3):nomatch; v16.uw=vlsr(v18.uw,r2) }
	{ v6.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r11++#1); v19.b=vlut32(v11.b,v24.b,#1); v21=vand(v18,v26) }
	{ v3.w+=vrmpy(v5.b,v22.b); v22.tmp=vmem(r16++#1); v5=vor(v14,v19); v14.b=vlut32(v11.b,v24.b,#2) }
	{ v3.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r16++#1); v5=vor(v5,v14); v2.b=vlut32(v13.b,v24.b,#0) }
	{ v3.w+=vrmpy(v17.b,v22.b); v22.tmp=vmem(r16++#1); v5.b|=vlut32(v11.b,v24.b,#3); v14=vand(v16,v27) }
	{ v6.w+=vrmpy(v17.b,v22.b); v22.tmp=vmem(r11++#1); v5.b|=vlut32(v11.b,v23.b,#4); v16=vand(v16,v26) }
	{ v6.w+=vrmpy(v15.b,v22.b); v22.tmp=vmem(r11++#1); v17.b=vlut32(v13.b,v24.b,#2); v19.w=vasl(v18.w,r2) }
	{ v6.w+=vrmpy(v7.b,v22.b); v22.tmp=vmem(r11++#1); v20.b=vlut32(v13.b,v24.b,#1); v12=vand(v19,v27) }
	{ v3.w+=vrmpy(v15.b,v22.b); v22.tmp=vmem(r16++#1); v5.b|=vlut32(v11.b,v23.b,#5); v2=vor(v2,v20) }
	{ v3.w+=vrmpy(v7.b,v22.b); v22.tmp=vmem(r16++#1); v5.b|=vlut32(v11.b,v23.b,#6); v2=vor(v2,v17) }
	{ v6.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r11++#1); v5.b|=vlut32(v11.b,v23.b,#7); v19=vand(v19,v26) }
	{ v3.w+=vrmpy(v9.b,v22.b); v22.tmp=vmem(r16++#1); v9=vxor(v5,v11); v2.b|=vlut32(v13.b,v24.b,#3) }
	{ v3.w+=vmpyie(v3.w,v8.h); v2.b|=vlut32(v13.b,v23.b,#4) }
	{ v6.w+=vmpyie(v6.w,v8.h); v8=vand(v9,v28); v9.uw=vrotr(v18.uw,v29.uw) }
	{ v3.sf=v3.w; v5=vxor(v11,v8); v8=vxor(v5,v8); v11=vand(v9,v27) }
	{ v5.sf=v6.w; v6=vxor(v5,v21); v10=vxor(v5,v10); v16=vxor(v8,v16) }
	{ v3.qf32=vmpy(v3.sf,v22.sf); v22.tmp=vmem(r17++#1); v2.b|=vlut32(v13.b,v23.b,#5) }
	{ v5.qf32=vmpy(v5.sf,v22.sf); v22.tmp=vmem(r12++#1); v2.b|=vlut32(v13.b,v23.b,#6) }
	{ v3.qf32=vadd(v1.qf32,v3.qf32); v1.b=vlut32(v6.b,v25.b,r0):nomatch; v6=vxor(v8,v14); v8=vand(v9,v26) }
	{ v5.qf32=vadd(v0.qf32,v5.qf32); v0.ub=vlsr(v10.ub,r3) }
	{ v2.b|=vlut32(v13.b,v23.b,#7); v10.w=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v6=vxor(v2,v13); v16.ub=vlsr(v6.ub,r3); v14.b=vlut32(v16.b,v25.b,r1):nomatch }
	{ v0=vand(v6,v28); v1.b=vlut32(v0.b,v25.b,r2):nomatch; v6.w=vrmpy(v1.b,v22.b); v22.tmp=vmem(r16++#1) }
	{ v20=vxor(v13,v0); v0=vxor(v2,v0); v10.w+=vrmpy(v14.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v0=vxor(v20,v19); v8=vxor(v20,v12); v11=vxor(v0,v8); v12=vxor(v0,v11) }
	{ v4.b=vlut32(v16.b,v25.b,r3):nomatch; v6.w+=vrmpy(v14.b,v22.b); v22.tmp=vmem(r16++#1); v14.uw=vrotr(v4.uw,v29.uw) }
	{ v10.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1); v8.ub=vlsr(v8.ub,r3); v2.b=vlut32(v11.b,v25.b,r1):nomatch }
	{ v6.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r16++#1); v0.b=vlut32(v0.b,v25.b,r0):nomatch; v1.ub=vlsr(v12.ub,r3) }
	{ v10.w+=vrmpy(v4.b,v22.b); v22.tmp=vmem(r11++#1); v8.b=vlut32(v8.b,v25.b,r2):nomatch }
	{ v6.w+=vrmpy(v4.b,v22.b); v22.tmp=vmem(r16++#1); v1.b=vlut32(v1.b,v25.b,r3):nomatch }
	{ v6.w+=vrmpy(v0.b,v22.b); v22.tmp=vmem(r16++#1) }
	{ v10.w+=vrmpy(v0.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v10.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v6.w+=vrmpy(v2.b,v22.b); v22.tmp=vmem(r16++#1) }
	{ v14=vand(v14,v22); v22.tmp=vmem(r28+#4) }
	{ v10.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v10.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r11++#1) }
	{ v6.w+=vrmpy(v8.b,v22.b); v22.tmp=vmem(r16++#1); r11=add(r11,#1024) }
	{ v6.w+=vrmpy(v1.b,v22.b); v22.tmp=vmem(r16++#1) }
	{ v10.w+=vmpyie(v10.w,v14.h); r16=add(r16,#1024); v1=vmemu(r10+#0) }
	{ v6.w+=vmpyie(v6.w,v14.h); r10=add(r10,#64) }
	{ v10.sf=v10.w; v1:0.qf32=vmpy(v1.hf,v22.hf); v22.tmp=vmem(r28+#1) }
	{ v0.sf=v6.w; v1=vand(q3,v0); v6=vand(q3,v1) }
	{ v10.qf32=vmpy(v10.sf,v22.sf); v22.tmp=vmem(r12++#1) }
	{ v0.qf32=vmpy(v0.sf,v22.sf); v22.tmp=vmem(r17++#1); r12=add(r12,r13); v6=vror(v6,r14) }
	{ v1.qf32=vadd(v5.qf32,v10.qf32); r17=add(r17,r13); v5=vor(v1,v6) }
	{ v9.qf32=vadd(v3.qf32,v0.qf32) }
	{ v1.qf32=vmpy(v1.qf32,v5.qf32) }
	{ v2.qf32=vmpy(v9.qf32,v5.qf32); v0=vmem(r8++#1) }
	{ v31.qf32=vadd(v31.qf32,v1.qf32); v1=vmem(r8++#1) }
	{ v30.qf32=vadd(v30.qf32,v2.qf32); v2=vmem(r8++#1); v3.b=vlut32(v0.b,v24.b,#0) }:endloop0
	{ v31.sf=v31.qf32 }
	{ v30.sf=v30.qf32 }
	{ vmem(r28+#2)=v31 }
	{ vmem(r28+#3)=v30 }
	{ r17:16=memd(r29+#0) }
	{ dealloc_return }
	.size g750x2_loop,.-g750x2_loop
