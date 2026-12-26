/* made by emit.py: g751, 281 packets per block of 8 tiles */
	.text
	.globl g751x2_loop
	.type g751x2_loop,@function
	.p2align 5
g751x2_loop:
	{ allocframe(#8) }
	{ memd(r29+#0)=r17:16 }
	{ r16=memw(r5+#1024) }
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
	{ v22=vmem(r28++#1) }
	{ v0=vmem(r8++#1) }
	{ v2=vmem(r8++#1); v3=vand(v0,v28); v5=vand(v0,v25) }
	{ v1=vmem(r8++#1); v7=vxor(v2,v3) }
	{ v3=vmem(r8++#1); v9.b=vlut32(v2.b,v23.b,#1); v10.w=vasl(v3.w,r4); v11=vxor(v1,v5) }
	{ v5.b=vlut32(v2.b,v23.b,#0); v7=vxor(v7,v10); v10.uw=vlsr(v5.uw,r4); v12=vand(v3,v27) }
	{ v5=vor(v5,v9); v9.b=vlut32(v2.b,v23.b,#2); v13.uw=vlsr(v3.uw,r2); v14=vand(v3,v26) }
	{ v5=vor(v5,v9); v9.b=vlut32(v1.b,v23.b,#0); v10=vxor(v11,v10); v11=vand(v13,v27) }
	{ v13=vmem(r9++#1); v5.b|=vlut32(v2.b,v23.b,#3); v16=vand(v13,v26) }
	{ v5.b|=vlut32(v2.b,v22.b,#4); v15=vand(v13,v21); v21.tmp=vmem(r28+#4) }
	{ v5.b|=vlut32(v2.b,v22.b,#5) }
	{ v4.b=vlut32(v1.b,v23.b,#1); v6.w=vasl(v3.w,r2) }
	{ v5.b|=vlut32(v2.b,v22.b,#6); v4=vor(v9,v4); v9=vand(v6,v27) }
	{ v3.b=vlut32(v1.b,v23.b,#2); v6.uw=vrotr(v3.uw,v21.uw); v21.tmp=vmem(r28+#5); v18=vand(v6,v26) }
	{ v5.b|=vlut32(v2.b,v22.b,#7); v2=vor(v4,v3); v4=vand(v6,v27) }
	{ v6=vxor(v5,v7); v2.b|=vlut32(v1.b,v23.b,#3); v3=vand(v6,v26) }
	{ v6=vand(v6,v29); v2.b|=vlut32(v1.b,v22.b,#4); v19=vmem(r8++#1) }
	{ v5=vxor(v7,v6); v6=vxor(v5,v6); v2.b|=vlut32(v1.b,v22.b,#5) }
	{ v2.b|=vlut32(v1.b,v22.b,#6); v5=vxor(v5,v14); v12=vxor(v5,v12) }
	{ v2.b|=vlut32(v1.b,v22.b,#7); v1=vxor(v6,v16); v6=vxor(v6,v11) }
	{ v5=vxor(v2,v10); v12.ub=vlsr(v12.ub,r3); v11.b=vlut32(v5.b,v24.b,r0):nomatch; v16=vmem(r8++#1) }
	{ v1=vand(v5,v29); v5.ub=vlsr(v6.ub,r3); v6.b=vlut32(v1.b,v24.b,r1):nomatch; v14=vmem(r8++#1) }
	{ v0=vxor(v10,v1); v1=vxor(v2,v1); v2.b=vlut32(v12.b,v24.b,r2):nomatch; v10.uw=vlsr(v0.uw,r1) }
	{ v0.b=vlut32(v5.b,v24.b,r3):nomatch; v4=vxor(v0,v18); v5=vxor(v0,v9); v9=vxor(v1,v4) }
	{ v1.w=vrmpy(v11.b,v21.b); v21.tmp=vmem(r11++#1); v3=vxor(v1,v3); v18.b=vlut32(v19.b,v23.b,#0) }
	{ v5.w=vrmpy(v11.b,v21.b); v21.tmp=vmem(r16++#1); v9.ub=vlsr(v5.ub,r3); v11.ub=vlsr(v9.ub,r3) }
	{ v5.w+=vrmpy(v2.b,v21.b); v21.tmp=vmem(r16++#1); v4.b=vlut32(v4.b,v24.b,r0):nomatch; v12=vand(v10,v28) }
	{ v1.w+=vrmpy(v2.b,v21.b); v21.tmp=vmem(r11++#1); v2.b=vlut32(v9.b,v24.b,r2):nomatch; v9=vxor(v19,v12) }
	{ v5.w+=vrmpy(v6.b,v21.b); v21.tmp=vmem(r16++#1); v11.b=vlut32(v11.b,v24.b,r3):nomatch; v12.w=vasl(v12.w,r4) }
	{ v1.w+=vrmpy(v6.b,v21.b); v21.tmp=vmem(r11++#1); v3.b=vlut32(v3.b,v24.b,r1):nomatch; v20=vxor(v9,v12) }
	{ v5.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1); v10.b=vlut32(v19.b,v23.b,#1); v6=vand(v10,v25) }
	{ v5.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r16++#1); v10=vor(v18,v10); v18.b=vlut32(v19.b,v23.b,#2) }
	{ v1.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1); v0=vor(v10,v18); v10.b=vlut32(v16.b,v23.b,#0) }
	{ v5.w+=vrmpy(v2.b,v21.b); v21.tmp=vmem(r16++#1); v0.b|=vlut32(v19.b,v23.b,#3); v18=vand(v14,v27) }
	{ v1.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r11++#1); v4.b=vlut32(v16.b,v23.b,#1); v9.uw=vlsr(v6.uw,r4) }
	{ v1.w+=vrmpy(v2.b,v21.b); v21.tmp=vmem(r11++#1); v0.b|=vlut32(v19.b,v22.b,#4); v2=vor(v10,v4) }
	{ v5.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1); v0.b|=vlut32(v19.b,v22.b,#5); v7=vxor(v16,v6) }
	{ v1.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v3.b=vlut32(v16.b,v23.b,#2); v6.uw=vlsr(v14.uw,r2) }
	{ v5.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r16++#1); v0.b|=vlut32(v19.b,v22.b,#6); v2=vor(v2,v3) }
	{ v1.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r11++#1); v2.b|=vlut32(v16.b,v23.b,#3); v7=vxor(v7,v9) }
	{ v0.b|=vlut32(v19.b,v22.b,#7); v19=vand(v14,v26); v9=vand(v6,v27) }
	{ v6=vxor(v0,v20); v2.b|=vlut32(v16.b,v22.b,#4); v11=vand(v6,v26) }
	{ v6=vand(v6,v29); v2.b|=vlut32(v16.b,v22.b,#5) }
	{ v0=vxor(v20,v6); v6=vxor(v0,v6); v2.b|=vlut32(v16.b,v22.b,#6) }
	{ v2.b|=vlut32(v16.b,v22.b,#7); v0=vxor(v0,v19); v16=vxor(v0,v18) }
	{ v6=vxor(v2,v7); v9.w=vasl(v14.w,r2); v19=vxor(v6,v11); v11=vxor(v6,v9) }
	{ v0=vand(v6,v29); v6.ub=vlsr(v16.ub,r3); v20.b=vlut32(v0.b,v24.b,r0):nomatch; v16=vand(v9,v27) }
	{ v7=vxor(v7,v0); v14.uw=vrotr(v14.uw,v21.uw); v21.tmp=vmem(r28+#5); v18.b=vlut32(v19.b,v24.b,r1):nomatch }
	{ v3.b=vlut32(v6.b,v24.b,r2):nomatch; v6=vand(v9,v26); v9=vxor(v7,v16); v16=vand(v14,v27) }
	{ v6.ub=vlsr(v11.ub,r3); v7.w=vrmpy(v20.b,v21.b); v21.tmp=vmem(r11++#1); v11=vxor(v7,v6) }
	{ v0=vxor(v2,v0); v2.w=vrmpy(v20.b,v21.b); v21.tmp=vmem(r16++#1); v14=vand(v14,v26) }
	{ v2.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1); v11.b=vlut32(v11.b,v24.b,r0):nomatch; v16=vxor(v0,v16) }
	{ v3.b=vlut32(v6.b,v24.b,r3):nomatch; v7.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v4.ub=vlsr(v9.ub,r3) }
	{ v2.w+=vrmpy(v18.b,v21.b); v21.tmp=vmem(r16++#1); v0=vxor(v0,v14); v14.ub=vlsr(v16.ub,r3) }
	{ v7.w+=vrmpy(v18.b,v21.b); v21.tmp=vmem(r11++#1); v4.b=vlut32(v4.b,v24.b,r2):nomatch; v18.uw=vlsr(v13.uw,r4) }
	{ v7.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v0.b=vlut32(v0.b,v24.b,r1):nomatch; v16.uw=vlsr(v13.uw,r0) }
	{ v14.b=vlut32(v14.b,v24.b,r3):nomatch; v7.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v2.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1) }
	.p2align 5
1:
	{ v2.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v7.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v2.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v2.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v7.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v7.w+=vrmpy(v14.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v2.w+=vrmpy(v14.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v5.w+=vmpyie(v5.w,v15.h); v14=vmem(r8++#1) }
	{ v1.w+=vmpyie(v1.w,v15.h); v8=vmem(r8++#1); v15=vand(v14,v28) }
	{ v5.sf=v5.w; v0=vmem(r8++#1); v4=vxor(v8,v15); v11=vand(v14,v25) }
	{ v1.sf=v1.w; v3=vmem(r8++#1); v17.b=vlut32(v8.b,v23.b,#0); v6=vxor(v0,v11) }
	{ v5.qf32=vmpy(v5.sf,v21.sf); v21.tmp=vmem(r17++#1); v15.b=vlut32(v8.b,v23.b,#1); v9.w=vasl(v15.w,r4) }
	{ v1.qf32=vmpy(v1.sf,v21.sf); v21.tmp=vmem(r12++#1); v15=vor(v17,v15); v17.b=vlut32(v8.b,v23.b,#2) }
	{ v4=vor(v15,v17); v9=vxor(v4,v9); v15.b=vlut32(v0.b,v23.b,#1); v17=vand(v3,v27) }
	{ v18=vand(v18,v21); v21.tmp=vmem(r28+#4); v4.b|=vlut32(v8.b,v23.b,#3); v20=vand(v3,v26) }
	{ v16.b=vlut32(v0.b,v23.b,#0); v19.uw=vlsr(v3.uw,r2); v10=vand(v16,v21); v21.tmp=vmem(r28+#4) }
	{ v4.b|=vlut32(v8.b,v22.b,#4); v15=vor(v16,v15); v16=vand(v19,v27) }
	{ v11.b=vlut32(v0.b,v23.b,#2); v19.uw=vlsr(v11.uw,r4); v12=vand(v19,v26) }
	{ v4.b|=vlut32(v8.b,v22.b,#5); v6=vor(v15,v11); v19=vxor(v6,v19) }
	{ v7.w+=vmpyie(v7.w,v18.h); v4.b|=vlut32(v8.b,v22.b,#6) }
	{ v2.w+=vmpyie(v2.w,v18.h); v4.b|=vlut32(v8.b,v22.b,#7) }
	{ v8=vxor(v4,v9); v6.b|=vlut32(v0.b,v23.b,#3) }
	{ v8=vand(v8,v29); v6.b|=vlut32(v0.b,v22.b,#4) }
	{ v4=vxor(v9,v8); v8=vxor(v4,v8); v6.b|=vlut32(v0.b,v22.b,#5) }
	{ v6.b|=vlut32(v0.b,v22.b,#6); v4=vxor(v4,v20); v18=vxor(v4,v17) }
	{ v6.b|=vlut32(v0.b,v22.b,#7); v0=vxor(v8,v12); v8=vxor(v8,v16) }
	{ v18=vxor(v6,v19); v12.w=vasl(v3.w,r2); v16.ub=vlsr(v18.ub,r3); v17=vmem(r8++#1) }
	{ v4=vand(v18,v29); v8.b=vlut32(v4.b,v24.b,r0):nomatch; v18.ub=vlsr(v8.ub,r3); v20=vand(v12,v27) }
	{ v4=vxor(v19,v4); v6=vxor(v6,v4); v12.b=vlut32(v16.b,v24.b,r2):nomatch; v11=vand(v12,v26) }
	{ v4.w=vrmpy(v8.b,v21.b); v21.tmp=vmem(r16++#1); v11=vxor(v4,v11); v20=vxor(v4,v20) }
	{ v0.uw=vrotr(v3.uw,v21.uw); v21.tmp=vmem(r28+#5); v3.b=vlut32(v0.b,v24.b,r1):nomatch }
	{ v8.w=vrmpy(v8.b,v21.b); v21.tmp=vmem(r11++#1); v20.ub=vlsr(v20.ub,r3); v16=vand(v0,v26) }
	{ v0.b=vlut32(v18.b,v24.b,r3):nomatch; v8.w+=vrmpy(v12.b,v21.b); v21.tmp=vmem(r11++#1); v18=vand(v0,v27) }
	{ v4.w+=vrmpy(v12.b,v21.b); v21.tmp=vmem(r16++#1); v6=vxor(v6,v16); v12=vxor(v6,v18) }
	{ v2.sf=v2.w; v4.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1); v19.b=vlut32(v11.b,v24.b,r0):nomatch }
	{ v3.sf=v7.w; v8.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v15.b=vlut32(v20.b,v24.b,r2):nomatch }
	{ v4.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1); v6.ub=vlsr(v12.ub,r3); v12.b=vlut32(v6.b,v24.b,r1):nomatch }
	{ v8.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1); v0.uw=vlsr(v14.uw,r1); v14.b=vlut32(v17.b,v23.b,#1) }
	{ v6.b=vlut32(v6.b,v24.b,r3):nomatch; v8.w+=vrmpy(v19.b,v21.b); v21.tmp=vmem(r11++#1); v7=vand(v0,v28) }
	{ v3.qf32=vmpy(v3.sf,v21.sf); v21.tmp=vmem(r12++#1); v20.b=vlut32(v17.b,v23.b,#0); v11=vxor(v17,v7) }
	{ v4.w+=vrmpy(v19.b,v21.b); v21.tmp=vmem(r16++#1); v14=vor(v20,v14); v19.b=vlut32(v17.b,v23.b,#2) }
	{ v1.qf32=vadd(v1.qf32,v3.qf32); v2.qf32=vmpy(v2.sf,v21.sf); v21.tmp=vmem(r17++#1); v3=vor(v14,v19) }
	{ v4.w+=vrmpy(v15.b,v21.b); v21.tmp=vmem(r16++#1); v3.b|=vlut32(v17.b,v23.b,#3); v0=vand(v0,v25) }
	{ v2.qf32=vadd(v5.qf32,v2.qf32); v8.w+=vrmpy(v15.b,v21.b); v21.tmp=vmem(r11++#1); v5.w=vasl(v7.w,r4) }
	{ v8.w+=vrmpy(v12.b,v21.b); v21.tmp=vmem(r11++#1); v3.b|=vlut32(v17.b,v22.b,#4); v16=vxor(v11,v5) }
	{ v4.w+=vrmpy(v12.b,v21.b); v21.tmp=vmem(r16++#1); v3.b|=vlut32(v17.b,v22.b,#5) }
	{ v8.w+=vrmpy(v6.b,v21.b); v21.tmp=vmem(r11++#1); v3.b|=vlut32(v17.b,v22.b,#6) }
	{ v4.w+=vrmpy(v6.b,v21.b); v21.tmp=vmem(r16++#1); v3.b|=vlut32(v17.b,v22.b,#7) }
	{ v6=vmem(r8++#1); v17=vxor(v3,v16); v12.uw=vlsr(v0.uw,r4); v5.uw=vlsr(v13.uw,r5) }
	{ v0=vmem(r8++#1); v17=vand(v17,v29); v11=vxor(v6,v0) }
	{ v11=vxor(v16,v17); v12.b=vlut32(v6.b,v23.b,#0); v16=vxor(v11,v12); v7=vand(v0,v27) }
	{ v4.w+=vmpyie(v4.w,v10.h); v15.b=vlut32(v6.b,v23.b,#1); v14.uw=vlsr(v0.uw,r2) }
	{ v7=vor(v12,v15); v12.b=vlut32(v6.b,v23.b,#2); v15=vand(v0,v26); v19=vxor(v11,v7) }
	{ v8.w+=vmpyie(v8.w,v10.h); v4.sf=v4.w; v7=vor(v7,v12) }
	{ v3=vxor(v3,v17); v7.b|=vlut32(v6.b,v23.b,#3); v17=vand(v14,v27) }
	{ v7.b|=vlut32(v6.b,v22.b,#4); v11=vxor(v11,v15); v15=vxor(v3,v17) }
	{ v7.b|=vlut32(v6.b,v22.b,#5); v5=vand(v14,v26); v14=vand(v5,v21); v21.tmp=vmem(r28+#4) }
	{ v4.qf32=vmpy(v4.sf,v21.sf); v21.tmp=vmem(r17++#1); v7.b|=vlut32(v6.b,v22.b,#6) }
	{ v7.b|=vlut32(v6.b,v22.b,#7); v6=vxor(v3,v5) }
	{ v8.sf=v8.w; v12=vxor(v7,v16); v17.ub=vlsr(v19.ub,r3); v19=vmem(r8++#1) }
	{ v11=vand(v12,v29); v12.w=vasl(v0.w,r2); v3.b=vlut32(v11.b,v24.b,r0):nomatch; v5=vmem(r8++#1) }
	{ v8.qf32=vmpy(v8.sf,v21.sf); v21.tmp=vmem(r12++#1); v16=vxor(v16,v11); v10=vand(v12,v27) }
	{ v0.uw=vrotr(v0.uw,v21.uw); v21.tmp=vmem(r28+#5); v10=vand(v12,v26); v12=vxor(v16,v10) }
	{ v7=vxor(v7,v11); v10.w=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v20=vxor(v16,v10) }
	{ v0.b=vlut32(v17.b,v24.b,r2):nomatch; v15.ub=vlsr(v15.ub,r3); v17=vand(v0,v26); v11=vand(v0,v27) }
	{ v3.b=vlut32(v6.b,v24.b,r1):nomatch; v6.w=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1); v12.ub=vlsr(v12.ub,r3) }
	{ v2.qf32=vadd(v2.qf32,v4.qf32); v4.b=vlut32(v15.b,v24.b,r3):nomatch; v6.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v1.qf32=vadd(v1.qf32,v8.qf32); v7.b=vlut32(v20.b,v24.b,r0):nomatch; v11=vxor(v7,v17); v8=vxor(v7,v11) }
	{ v10.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1); v0.b=vlut32(v12.b,v24.b,r2):nomatch; v12=vand(v19,v28) }
	{ v10.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v8.ub=vlsr(v8.ub,r3); v11.b=vlut32(v11.b,v24.b,r1):nomatch }
	{ v6.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1); v3.b=vlut32(v5.b,v23.b,#0); v17.w=vasl(v12.w,r4) }
	{ v6.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r16++#1); v8.b=vlut32(v8.b,v24.b,r3):nomatch; v12=vxor(v5,v12) }
	{ v10.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r11++#1); v4.b=vlut32(v5.b,v23.b,#1); v12=vxor(v12,v17) }
	{ v10.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r11++#1); v3=vor(v3,v4); v4.b=vlut32(v5.b,v23.b,#2) }
	{ v6.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r16++#1); v3=vor(v3,v4); v4=vand(v19,v25) }
	{ v10.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1); v3.b|=vlut32(v5.b,v23.b,#3) }
	{ v6.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1); v3.b|=vlut32(v5.b,v22.b,#4) }
	{ v6.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r16++#1); v3.b|=vlut32(v5.b,v22.b,#5) }
	{ v10.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r11++#1); v3.b|=vlut32(v5.b,v22.b,#6) }
	{ v6.w+=vrmpy(v8.b,v21.b); v21.tmp=vmem(r16++#1); v3.b|=vlut32(v5.b,v22.b,#7) }
	{ v10.w+=vrmpy(v8.b,v21.b); v21.tmp=vmem(r11++#1); v8=vxor(v3,v12); v9.uw=vlsr(v4.uw,r4) }
	{ v10.w+=vmpyie(v10.w,v14.h); v8=vmem(r8++#1); v5=vand(v8,v29) }
	{ v6.w+=vmpyie(v6.w,v14.h); v4=vmem(r8++#1); v14=vxor(v8,v4) }
	{ v10.sf=v10.w; v11.b=vlut32(v8.b,v23.b,#1); v0=vand(v4,v26); v7=vand(v4,v27) }
	{ v6.sf=v6.w; v9=vxor(v12,v5); v15.b=vlut32(v8.b,v23.b,#0); v20=vxor(v14,v9) }
	{ v10.qf32=vmpy(v10.sf,v21.sf); v21.tmp=vmem(r12++#1); v11=vor(v15,v11); v17.b=vlut32(v8.b,v23.b,#2) }
	{ v6.qf32=vmpy(v6.sf,v21.sf); v21.tmp=vmem(r17++#1); v11=vor(v11,v17); v17.uw=vlsr(v4.uw,r2) }
	{ v11.b|=vlut32(v8.b,v23.b,#3); v7=vxor(v9,v7); v15=vand(v17,v27) }
	{ v0=vxor(v3,v5); v11.b|=vlut32(v8.b,v22.b,#4); v14=vxor(v9,v0) }
	{ v11.b|=vlut32(v8.b,v22.b,#5); v15=vand(v17,v26); v17=vxor(v0,v15) }
	{ v11.b|=vlut32(v8.b,v22.b,#6); v0=vxor(v0,v15) }
	{ v11.b|=vlut32(v8.b,v22.b,#7) }
	{ v1.qf32=vadd(v1.qf32,v10.qf32); v2.qf32=vadd(v2.qf32,v6.qf32); v6=vxor(v11,v20) }
	{ v6=vand(v6,v29); v7.w=vasl(v4.w,r2); v10.ub=vlsr(v7.ub,r3) }
	{ v14=vxor(v20,v6); v17.b=vlut32(v14.b,v24.b,r0):nomatch; v20.ub=vlsr(v17.ub,r3); v8=vand(v7,v27) }
	{ v6=vxor(v11,v6); v7.b=vlut32(v10.b,v24.b,r2):nomatch; v8=vand(v7,v26); v10=vxor(v14,v8) }
	{ v4.uw=vrotr(v4.uw,v21.uw); v21.tmp=vmem(r28+#5); v8.b=vlut32(v20.b,v24.b,r3):nomatch; v5=vxor(v14,v8) }
	{ v0.b=vlut32(v0.b,v24.b,r1):nomatch; v14.w=vrmpy(v17.b,v21.b); v21.tmp=vmem(r16++#1); v20=vand(v4,v27) }
	{ v14.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r16++#1); v4.b=vlut32(v5.b,v24.b,r0):nomatch; v5=vand(v4,v26) }
	{ v5.w=vrmpy(v17.b,v21.b); v21.tmp=vmem(r11++#1); v6=vxor(v6,v5); v17=vxor(v6,v20) }
	{ v14.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1); v10.ub=vlsr(v10.ub,r3); v20.uw=vlsr(v13.uw,r6) }
	{ v5.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r11++#1); v6.ub=vlsr(v17.ub,r3); v7.b=vlut32(v6.b,v24.b,r1):nomatch }
	{ v5.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1); v0.b=vlut32(v10.b,v24.b,r2):nomatch; v10.uw=vlsr(v19.uw,r1) }
	{ v5.w+=vrmpy(v8.b,v21.b); v21.tmp=vmem(r11++#1); v6.b=vlut32(v6.b,v24.b,r3):nomatch; v19=vand(v10,v28) }
	{ v5.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r11++#1); v10=vand(v10,v25); v17.uw=vlsr(v13.uw,r7) }
	{ v14.w+=vrmpy(v8.b,v21.b); v21.tmp=vmem(r16++#1); v15.w=vasl(v19.w,r4) }
	{ v14.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r16++#1); v4.uw=vlsr(v10.uw,r4) }
	{ v5.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v14.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v5.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v14.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v5.w+=vrmpy(v6.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v14.w+=vrmpy(v6.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v20=vand(v20,v21); v21.tmp=vmem(r28+#4) }
	{ v8=vmem(r8++#1) }
	{ v14.w+=vmpyie(v14.w,v20.h); v19=vmem(r8++#1); v6=vxor(v8,v19) }
	{ v5.w+=vmpyie(v5.w,v20.h); v20=vmem(r8++#1); v7.b=vlut32(v8.b,v23.b,#1) }
	{ v6.sf=v14.w; v14.b=vlut32(v8.b,v23.b,#0); v15=vxor(v6,v15); v0=vand(v20,v27) }
	{ v5.sf=v5.w; v7=vor(v14,v7); v10.b=vlut32(v8.b,v23.b,#2); v14=vxor(v19,v10) }
	{ v6.qf32=vmpy(v6.sf,v21.sf); v21.tmp=vmem(r17++#1); v7=vor(v7,v10); v10.b=vlut32(v19.b,v23.b,#0) }
	{ v5.qf32=vmpy(v5.sf,v21.sf); v21.tmp=vmem(r12++#1); v7.b|=vlut32(v8.b,v23.b,#3) }
	{ v7.b|=vlut32(v8.b,v22.b,#4); v4=vxor(v14,v4); v14=vand(v20,v26) }
	{ v2.qf32=vadd(v2.qf32,v6.qf32); v16.b=vlut32(v19.b,v23.b,#2); v6=vand(v17,v21); v21.tmp=vmem(r28+#4) }
	{ v7.b|=vlut32(v8.b,v22.b,#5) }
	{ v9.qf32=vadd(v1.qf32,v5.qf32); v1.b=vlut32(v19.b,v23.b,#1) }
	{ v7.b|=vlut32(v8.b,v22.b,#6); v1=vor(v10,v1) }
	{ v7.b|=vlut32(v8.b,v22.b,#7); v1=vor(v1,v16) }
	{ v8=vxor(v7,v15); v1.b|=vlut32(v19.b,v23.b,#3) }
	{ v8=vand(v8,v29); v1.b|=vlut32(v19.b,v22.b,#4) }
	{ v7=vxor(v15,v8); v8=vxor(v7,v8); v1.b|=vlut32(v19.b,v22.b,#5) }
	{ v1.b|=vlut32(v19.b,v22.b,#6); v0=vxor(v7,v14); v7=vxor(v7,v0) }
	{ v1.b|=vlut32(v19.b,v22.b,#7); v19=vmem(r8++#1) }
	{ v14=vxor(v1,v4); v15.uw=vlsr(v20.uw,r2); v16.w=vasl(v20.w,r2); v10=vmem(r8++#1) }
	{ v7=vand(v14,v29); v17.ub=vlsr(v7.ub,r3); v14=vand(v15,v26); v15=vand(v15,v27) }
	{ v4=vxor(v4,v7); v8=vxor(v8,v14); v14=vxor(v8,v15); v15=vand(v16,v27) }
	{ v0.uw=vrotr(v20.uw,v21.uw); v21.tmp=vmem(r28+#5); v16.b=vlut32(v0.b,v24.b,r0):nomatch; v11=vand(v16,v26) }
	{ v14.b=vlut32(v17.b,v24.b,r2):nomatch; v15.ub=vlsr(v14.ub,r3); v17=vxor(v4,v15); v20=vand(v0,v27) }
	{ v5.b=vlut32(v8.b,v24.b,r1):nomatch; v4.w=vrmpy(v16.b,v21.b); v21.tmp=vmem(r16++#1); v8=vxor(v4,v11) }
	{ v1=vxor(v1,v7); v0.w=vrmpy(v16.b,v21.b); v21.tmp=vmem(r11++#1); v7=vand(v0,v26) }
	{ v0.w+=vrmpy(v14.b,v21.b); v21.tmp=vmem(r11++#1); v1=vxor(v1,v7); v16=vxor(v1,v20) }
	{ v15.b=vlut32(v15.b,v24.b,r3):nomatch; v0.w+=vrmpy(v5.b,v21.b); v21.tmp=vmem(r11++#1); v17.ub=vlsr(v17.ub,r3) }
	{ v4.w+=vrmpy(v14.b,v21.b); v21.tmp=vmem(r16++#1); v7.b=vlut32(v8.b,v24.b,r0):nomatch; v8.ub=vlsr(v16.ub,r3) }
	{ v4.w+=vrmpy(v5.b,v21.b); v21.tmp=vmem(r16++#1); v5.b=vlut32(v17.b,v24.b,r2):nomatch; v17=vand(v19,v28) }
	{ v4.w+=vrmpy(v15.b,v21.b); v21.tmp=vmem(r16++#1); v14.b=vlut32(v1.b,v24.b,r1):nomatch; v1=vxor(v10,v17) }
	{ v0.w+=vrmpy(v15.b,v21.b); v21.tmp=vmem(r11++#1); v8.b=vlut32(v8.b,v24.b,r3):nomatch; v15.w=vasl(v17.w,r4) }
	{ v0.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r11++#1); v1.b=vlut32(v10.b,v23.b,#0); v15=vxor(v1,v15) }
	{ v4.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r16++#1); v7.b=vlut32(v10.b,v23.b,#1); v17=vand(v19,v25) }
	{ v4.w+=vrmpy(v5.b,v21.b); v21.tmp=vmem(r16++#1); v1=vor(v1,v7); v7.b=vlut32(v10.b,v23.b,#2) }
	{ v0.w+=vrmpy(v5.b,v21.b); v21.tmp=vmem(r11++#1); v1=vor(v1,v7); v5.uw=vlsr(v17.uw,r4) }
	{ v4.w+=vrmpy(v14.b,v21.b); v21.tmp=vmem(r16++#1); v1.b|=vlut32(v10.b,v23.b,#3) }
	{ v0.w+=vrmpy(v14.b,v21.b); v21.tmp=vmem(r11++#1); v1.b|=vlut32(v10.b,v22.b,#4) }
	{ v0.w+=vrmpy(v8.b,v21.b); v21.tmp=vmem(r11++#1); v1.b|=vlut32(v10.b,v22.b,#5) }
	{ v4.w+=vrmpy(v8.b,v21.b); v21.tmp=vmem(r16++#1); v1.b|=vlut32(v10.b,v22.b,#6) }
	{ v0.w+=vmpyie(v0.w,v6.h); v8=vmem(r8++#1); v14.uw=vlsr(v13.uw,r15) }
	{ v4.w+=vmpyie(v4.w,v6.h); v6=vmem(r8++#1); v17=vxor(v8,v17) }
	{ v0.sf=v0.w; v20.b=vlut32(v8.b,v23.b,#0); v7=vand(v6,v26); v16=vand(v6,v27) }
	{ v4.sf=v4.w; v5.b=vlut32(v8.b,v23.b,#1); v17=vxor(v17,v5) }
	{ v0.qf32=vmpy(v0.sf,v21.sf); v21.tmp=vmem(r12++#1); v5=vor(v20,v5); v20.b=vlut32(v8.b,v23.b,#2) }
	{ v4.qf32=vmpy(v4.sf,v21.sf); v21.tmp=vmem(r17++#1); v5=vor(v5,v20); v20.uw=vlsr(v6.uw,r2) }
	{ v0.qf32=vadd(v9.qf32,v0.qf32); v3.w=vasl(v6.w,r2); v9=vand(v20,v26); v20=vand(v20,v27) }
	{ v2.qf32=vadd(v2.qf32,v4.qf32); v6.uw=vrotr(v6.uw,v21.uw); v21.tmp=vmem(r28+#5); v4=vand(v3,v27) }
	{ v5.b|=vlut32(v8.b,v23.b,#3); v3=vand(v3,v26); v11=vand(v6,v27) }
	{ v1.b|=vlut32(v10.b,v22.b,#7); v6=vand(v6,v26); v10=vand(v14,v21); v21.tmp=vmem(r28+#4) }
	{ v14=vxor(v1,v15); v5.b|=vlut32(v8.b,v22.b,#4) }
	{ v14=vand(v14,v29); v5.b|=vlut32(v8.b,v22.b,#5); v12=vmem(r8++#1) }
	{ v1=vxor(v15,v14); v14=vxor(v1,v14); v5.b|=vlut32(v8.b,v22.b,#6) }
	{ v5.b|=vlut32(v8.b,v22.b,#7); v1=vxor(v1,v7); v7=vxor(v1,v16) }
	{ v9=vxor(v5,v17); v14=vxor(v14,v9); v20=vxor(v14,v20); v18.b=vlut32(v12.b,v23.b,#0) }
	{ v1=vand(v9,v29); v7.ub=vlsr(v7.ub,r3); v9.b=vlut32(v1.b,v24.b,r0):nomatch; v8=vmem(r8++#1) }
	{ v1=vxor(v17,v1); v5=vxor(v5,v1); v14.ub=vlsr(v20.ub,r3); v17.b=vlut32(v14.b,v24.b,r1):nomatch }
	{ v1.b=vlut32(v7.b,v24.b,r2):nomatch; v3=vxor(v1,v3); v4=vxor(v1,v4); v7=vxor(v5,v11) }
	{ v5.b=vlut32(v14.b,v24.b,r3):nomatch; v14.w=vrmpy(v9.b,v21.b); v21.tmp=vmem(r11++#1); v6=vxor(v5,v6) }
	{ v14.w+=vrmpy(v1.b,v21.b); v21.tmp=vmem(r11++#1); v4.ub=vlsr(v4.ub,r3); v3.b=vlut32(v3.b,v24.b,r0):nomatch }
	{ v6.w=vrmpy(v9.b,v21.b); v21.tmp=vmem(r16++#1); v7.ub=vlsr(v7.ub,r3); v9.b=vlut32(v6.b,v24.b,r1):nomatch }
	{ v6.w+=vrmpy(v1.b,v21.b); v21.tmp=vmem(r16++#1); v1.b=vlut32(v4.b,v24.b,r2):nomatch; v4.uw=vlsr(v19.uw,r1) }
	{ v6.w+=vrmpy(v17.b,v21.b); v21.tmp=vmem(r16++#1); v7.b=vlut32(v7.b,v24.b,r3):nomatch; v19=vand(v4,v28) }
	{ v14.w+=vrmpy(v17.b,v21.b); v21.tmp=vmem(r11++#1); v17.b=vlut32(v12.b,v23.b,#1); v11=vxor(v12,v19) }
	{ v14.w+=vrmpy(v5.b,v21.b); v21.tmp=vmem(r11++#1); v17=vor(v18,v17); v18.b=vlut32(v12.b,v23.b,#2) }
	{ v6.w+=vrmpy(v5.b,v21.b); v21.tmp=vmem(r16++#1); v5=vor(v17,v18); v17.b=vlut32(v8.b,v23.b,#1) }
	{ v14.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v5.b|=vlut32(v12.b,v23.b,#3); v15=vand(v4,v25) }
	{ v6.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1); v3.w=vasl(v19.w,r4); v19.b=vlut32(v8.b,v23.b,#0) }
	{ v6.w+=vrmpy(v1.b,v21.b); v21.tmp=vmem(r16++#1); v17=vor(v19,v17); v19.b=vlut32(v8.b,v23.b,#2) }
	{ v14.w+=vrmpy(v1.b,v21.b); v21.tmp=vmem(r11++#1); v5.b|=vlut32(v12.b,v22.b,#4); v1=vor(v17,v19) }
	{ v6.w+=vrmpy(v9.b,v21.b); v21.tmp=vmem(r16++#1); v5.b|=vlut32(v12.b,v22.b,#5); v3=vxor(v11,v3) }
	{ v6.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r16++#1); v5.b|=vlut32(v12.b,v22.b,#6); v11=vxor(v8,v15) }
	{ v14.w+=vrmpy(v9.b,v21.b); v21.tmp=vmem(r11++#1); v5.b|=vlut32(v12.b,v22.b,#7) }
	{ v14.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r11++#1); v7=vxor(v5,v3); v1.b|=vlut32(v8.b,v23.b,#3) }
	{ v6.w+=vmpyie(v6.w,v10.h); v7=vmem(r8++#1); v9=vand(v7,v29) }
	{ v14.w+=vmpyie(v14.w,v10.h); v1.b|=vlut32(v8.b,v22.b,#4) }
	{ v6.sf=v6.w; v15.uw=vlsr(v15.uw,r4); v10=vand(v7,v26); v12=vand(v7,v27) }
	{ v3.sf=v14.w; v11=vxor(v3,v9); v14=vxor(v11,v15); v15.uw=vlsr(v7.uw,r2) }
	{ v6.qf32=vmpy(v6.sf,v21.sf); v21.tmp=vmem(r17++#1); v1.b|=vlut32(v8.b,v22.b,#5) }
	{ v3.qf32=vmpy(v3.sf,v21.sf); v21.tmp=vmem(r12++#1); v1.b|=vlut32(v8.b,v22.b,#6) }
	{ v2.qf32=vadd(v2.qf32,v6.qf32); v6=vxor(v11,v10); v10=vxor(v11,v12); v11=vand(v15,v26) }
	{ v3.qf32=vadd(v0.qf32,v3.qf32); v0=vxor(v5,v9); v5.w=vasl(v7.w,r2); v9=vand(v15,v27) }
	{ v1.b|=vlut32(v8.b,v22.b,#7); v8=vxor(v0,v9); v9=vand(v5,v27) }
	{ v0=vxor(v1,v14); v6.ub=vlsr(v10.ub,r3); v12.b=vlut32(v6.b,v24.b,r0):nomatch; v10=vxor(v0,v11) }
	{ v0=vand(v0,v29); v5.uw=vrotr(v7.uw,v21.uw); v21.tmp=vmem(r28+#5); v7=vand(v5,v26) }
	{ v0=vxor(v14,v0); v1=vxor(v1,v0); v11.b=vlut32(v6.b,v24.b,r2):nomatch; v6.ub=vlsr(v8.ub,r3) }
	{ v0.b=vlut32(v10.b,v24.b,r1):nomatch; v7=vxor(v0,v7); v9=vxor(v0,v9); v10=vand(v5,v27) }
	{ v5.b=vlut32(v6.b,v24.b,r3):nomatch; v6.w=vrmpy(v12.b,v21.b); v21.tmp=vmem(r11++#1); v8=vand(v5,v26) }
	{ v9.w=vrmpy(v12.b,v21.b); v21.tmp=vmem(r16++#1); v10.ub=vlsr(v9.ub,r3); v12=vxor(v1,v10) }
	{ v9.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r16++#1); v1.b=vlut32(v7.b,v24.b,r0):nomatch; v7=vxor(v1,v8) }
	{ v9.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1); v10.b=vlut32(v10.b,v24.b,r2):nomatch; v12.ub=vlsr(v12.ub,r3) }
	{ v6.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r11++#1); v7.b=vlut32(v7.b,v24.b,r1):nomatch }
	{ v6.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1); v0.b=vlut32(v12.b,v24.b,r3):nomatch }
	{ v9.w+=vrmpy(v5.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v6.w+=vrmpy(v5.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v6.w+=vrmpy(v1.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v9.w+=vrmpy(v1.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v13.uw=vrotr(v13.uw,v21.uw); v21.tmp=vmem(r28+#5) }
	{ v9.w+=vrmpy(v10.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v6.w+=vrmpy(v10.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v13=vand(v13,v21); v21.tmp=vmem(r28+#4) }
	{ v9.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r16++#1) }
	{ v6.w+=vrmpy(v7.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v6.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v6.w+=vmpyie(v6.w,v13.h); r11=add(r11,#1024); v7=vmemu(r10+#0) }
	{ v9.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1); r10=add(r10,#64) }
	{ v6.sf=v6.w; v9.w+=vmpyie(v9.w,v13.h); r16=add(r16,#1024) }
	{ v1:0.qf32=vmpy(v7.hf,v21.hf); v21.tmp=vmem(r28+#1) }
	{ v6.qf32=vmpy(v6.sf,v21.sf); v21.tmp=vmem(r12++#1); v9.sf=v9.w; v7=vand(q3,v1) }
	{ r12=add(r12,r13); v0=vand(q3,v0) }
	{ v1.qf32=vadd(v3.qf32,v6.qf32); v3.qf32=vmpy(v9.sf,v21.sf); v21.tmp=vmem(r17++#1); v6=vror(v7,r14) }
	{ r17=add(r17,r13); v4=vor(v0,v6); v0=vmem(r8++#1) }
	{ v6.qf32=vadd(v2.qf32,v3.qf32); v2=vmem(r8++#1); v3=vand(v0,v28); v5=vand(v0,v25) }
	{ v8.qf32=vmpy(v1.qf32,v4.qf32); v1=vmem(r8++#1); v7=vxor(v2,v3) }
	{ v3=vmem(r8++#1); v9.b=vlut32(v2.b,v23.b,#1); v10.w=vasl(v3.w,r4); v11=vxor(v1,v5) }
	{ v5.b=vlut32(v2.b,v23.b,#0); v7=vxor(v7,v10); v10.uw=vlsr(v5.uw,r4); v12=vand(v3,v27) }
	{ v5=vor(v5,v9); v9.b=vlut32(v2.b,v23.b,#2); v13.uw=vlsr(v3.uw,r2); v14=vand(v3,v26) }
	{ v5=vor(v5,v9); v9.b=vlut32(v1.b,v23.b,#0); v10=vxor(v11,v10); v11=vand(v13,v27) }
	{ v13=vmem(r9++#1); v5.b|=vlut32(v2.b,v23.b,#3); v16=vand(v13,v26) }
	{ v5.b|=vlut32(v2.b,v22.b,#4); v15=vand(v13,v21); v21.tmp=vmem(r28+#4) }
	{ v17.qf32=vmpy(v6.qf32,v4.qf32); v5.b|=vlut32(v2.b,v22.b,#5) }
	{ v4.b=vlut32(v1.b,v23.b,#1); v6.w=vasl(v3.w,r2) }
	{ v5.b|=vlut32(v2.b,v22.b,#6); v4=vor(v9,v4); v9=vand(v6,v27) }
	{ v3.b=vlut32(v1.b,v23.b,#2); v6.uw=vrotr(v3.uw,v21.uw); v21.tmp=vmem(r28+#5); v18=vand(v6,v26) }
	{ v5.b|=vlut32(v2.b,v22.b,#7); v2=vor(v4,v3); v4=vand(v6,v27) }
	{ v6=vxor(v5,v7); v2.b|=vlut32(v1.b,v23.b,#3); v3=vand(v6,v26) }
	{ v6=vand(v6,v29); v2.b|=vlut32(v1.b,v22.b,#4); v19=vmem(r8++#1) }
	{ v5=vxor(v7,v6); v6=vxor(v5,v6); v2.b|=vlut32(v1.b,v22.b,#5) }
	{ v2.b|=vlut32(v1.b,v22.b,#6); v5=vxor(v5,v14); v12=vxor(v5,v12) }
	{ v2.b|=vlut32(v1.b,v22.b,#7); v1=vxor(v6,v16); v6=vxor(v6,v11) }
	{ v5=vxor(v2,v10); v12.ub=vlsr(v12.ub,r3); v11.b=vlut32(v5.b,v24.b,r0):nomatch; v16=vmem(r8++#1) }
	{ v1=vand(v5,v29); v5.ub=vlsr(v6.ub,r3); v6.b=vlut32(v1.b,v24.b,r1):nomatch; v14=vmem(r8++#1) }
	{ v0=vxor(v10,v1); v1=vxor(v2,v1); v2.b=vlut32(v12.b,v24.b,r2):nomatch; v10.uw=vlsr(v0.uw,r1) }
	{ v0.b=vlut32(v5.b,v24.b,r3):nomatch; v4=vxor(v0,v18); v5=vxor(v0,v9); v9=vxor(v1,v4) }
	{ v1.w=vrmpy(v11.b,v21.b); v21.tmp=vmem(r11++#1); v3=vxor(v1,v3); v18.b=vlut32(v19.b,v23.b,#0) }
	{ v5.w=vrmpy(v11.b,v21.b); v21.tmp=vmem(r16++#1); v9.ub=vlsr(v5.ub,r3); v11.ub=vlsr(v9.ub,r3) }
	{ v5.w+=vrmpy(v2.b,v21.b); v21.tmp=vmem(r16++#1); v4.b=vlut32(v4.b,v24.b,r0):nomatch; v12=vand(v10,v28) }
	{ v1.w+=vrmpy(v2.b,v21.b); v21.tmp=vmem(r11++#1); v2.b=vlut32(v9.b,v24.b,r2):nomatch; v9=vxor(v19,v12) }
	{ v5.w+=vrmpy(v6.b,v21.b); v21.tmp=vmem(r16++#1); v11.b=vlut32(v11.b,v24.b,r3):nomatch; v12.w=vasl(v12.w,r4) }
	{ v1.w+=vrmpy(v6.b,v21.b); v21.tmp=vmem(r11++#1); v3.b=vlut32(v3.b,v24.b,r1):nomatch; v20=vxor(v9,v12) }
	{ v5.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r16++#1); v10.b=vlut32(v19.b,v23.b,#1); v6=vand(v10,v25) }
	{ v5.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r16++#1); v10=vor(v18,v10); v18.b=vlut32(v19.b,v23.b,#2) }
	{ v1.w+=vrmpy(v0.b,v21.b); v21.tmp=vmem(r11++#1); v0=vor(v10,v18); v10.b=vlut32(v16.b,v23.b,#0) }
	{ v5.w+=vrmpy(v2.b,v21.b); v21.tmp=vmem(r16++#1); v0.b|=vlut32(v19.b,v23.b,#3); v18=vand(v14,v27) }
	{ v1.w+=vrmpy(v4.b,v21.b); v21.tmp=vmem(r11++#1); v4.b=vlut32(v16.b,v23.b,#1); v9.uw=vlsr(v6.uw,r4) }
	{ v1.w+=vrmpy(v2.b,v21.b); v21.tmp=vmem(r11++#1); v0.b|=vlut32(v19.b,v22.b,#4); v2=vor(v10,v4) }
	{ v5.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1); v0.b|=vlut32(v19.b,v22.b,#5); v7=vxor(v16,v6) }
	{ v1.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v3.b=vlut32(v16.b,v23.b,#2); v6.uw=vlsr(v14.uw,r2) }
	{ v5.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r16++#1); v0.b|=vlut32(v19.b,v22.b,#6); v2=vor(v2,v3) }
	{ v1.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r11++#1); v2.b|=vlut32(v16.b,v23.b,#3); v7=vxor(v7,v9) }
	{ v0.b|=vlut32(v19.b,v22.b,#7); v19=vand(v14,v26); v9=vand(v6,v27) }
	{ v6=vxor(v0,v20); v2.b|=vlut32(v16.b,v22.b,#4); v11=vand(v6,v26) }
	{ v6=vand(v6,v29); v2.b|=vlut32(v16.b,v22.b,#5) }
	{ v0=vxor(v20,v6); v6=vxor(v0,v6); v2.b|=vlut32(v16.b,v22.b,#6) }
	{ v2.b|=vlut32(v16.b,v22.b,#7); v0=vxor(v0,v19); v16=vxor(v0,v18) }
	{ v6=vxor(v2,v7); v9.w=vasl(v14.w,r2); v19=vxor(v6,v11); v11=vxor(v6,v9) }
	{ v0=vand(v6,v29); v6.ub=vlsr(v16.ub,r3); v20.b=vlut32(v0.b,v24.b,r0):nomatch; v16=vand(v9,v27) }
	{ v7=vxor(v7,v0); v14.uw=vrotr(v14.uw,v21.uw); v21.tmp=vmem(r28+#5); v18.b=vlut32(v19.b,v24.b,r1):nomatch }
	{ v3.b=vlut32(v6.b,v24.b,r2):nomatch; v6=vand(v9,v26); v9=vxor(v7,v16); v16=vand(v14,v27) }
	{ v6.ub=vlsr(v11.ub,r3); v7.w=vrmpy(v20.b,v21.b); v21.tmp=vmem(r11++#1); v11=vxor(v7,v6) }
	{ v0=vxor(v2,v0); v2.w=vrmpy(v20.b,v21.b); v21.tmp=vmem(r16++#1); v14=vand(v14,v26) }
	{ v2.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1); v11.b=vlut32(v11.b,v24.b,r0):nomatch; v16=vxor(v0,v16) }
	{ v3.b=vlut32(v6.b,v24.b,r3):nomatch; v7.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v4.ub=vlsr(v9.ub,r3) }
	{ v2.w+=vrmpy(v18.b,v21.b); v21.tmp=vmem(r16++#1); v0=vxor(v0,v14); v14.ub=vlsr(v16.ub,r3) }
	{ v7.w+=vrmpy(v18.b,v21.b); v21.tmp=vmem(r11++#1); v4.b=vlut32(v4.b,v24.b,r2):nomatch; v18.uw=vlsr(v13.uw,r4) }
	{ v7.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r11++#1); v0.b=vlut32(v0.b,v24.b,r1):nomatch; v16.uw=vlsr(v13.uw,r0) }
	{ v30.qf32=vadd(v30.qf32,v17.qf32); v14.b=vlut32(v14.b,v24.b,r3):nomatch; v7.w+=vrmpy(v11.b,v21.b); v21.tmp=vmem(r11++#1) }
	{ v31.qf32=vadd(v31.qf32,v8.qf32); v2.w+=vrmpy(v3.b,v21.b); v21.tmp=vmem(r16++#1) }:endloop0
	{ v31.sf=v31.qf32 }
	{ v30.sf=v30.qf32 }
	{ vmem(r28+#2)=v31 }
	{ vmem(r28+#3)=v30 }
	{ r17:16=memd(r29+#0) }
	{ dealloc_return }
	.size g751x2_loop,.-g751x2_loop
