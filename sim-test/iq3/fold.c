/* fold.c SEED SECONDS PAIRING: relabel IQ3_S so that the two extra label bits only flip one visible bit of two positions each.
 * P[p][G][t][side]: magnitude code of position p; label l gives (G, side) per position, its table entry gives t (2 bits per position).
 * Bit b8 flips side of positions A,B; b9 of C,D. Every grid entry has to be reached by some (l, b8, b9). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "iq3s_grid.h"
typedef unsigned long long u64; static u64 x; static inline unsigned rnd(void){ x^=x<<13; x^=x>>7; x^=x<<17; return (unsigned)(x>>24); }
static int id[4096], cnt[513], unc; static unsigned char P[4][2][4][2], T[256][4]; static int pr[4];
static inline int at(int l,const unsigned char*t,int b){ int c=0; for(int i=0;i<4;i++){ int g=l>>2*i&3, s=(g&1)^(i<2?b&1:b>>1); c|=P[i][g>>1][t[i]][s]<<3*pr[i]; } return id[c]; }
static inline int add(int k){ if(k==512) return 0; if(cnt[k]++==0){ unc--; return -1; } return 0; }
static inline void del(int k){ if(k<512 && --cnt[k]==0) unc++; }
int main(int c,char**v){ x=strtoull(v[1],0,0)*0x9E3779B97F4A7C15ull|1; double lim=atof(v[2]); int q=atoi(v[3]); static const int PR[3][4]={{0,2,1,3},{0,1,2,3},{0,3,1,2}}; memcpy(pr,PR[q],sizeof pr);
  for(int i=0;i<4096;i++) id[i]=512; for(int i=0;i<512;i++) id[Y[i][0]|Y[i][1]<<3|Y[i][2]<<6|Y[i][3]<<9]=i;
  int best=512; clock_t t0=clock(); 
  while((double)(clock()-t0)/CLOCKS_PER_SEC<lim){ memset(cnt,0,sizeof cnt); unc=512; for(int p=0;p<4;p++) for(int i=0;i<16;i++) P[p][i>>3][i>>1&3][i&1]=(i<8?i:rnd()&7); for(int p=0;p<4;p++) for(int i=15;i>0;i--){ int j=rnd()%(i+1); unsigned char*a=&P[p][0][0][0],z=a[i]; a[i]=a[j]; a[j]=z; }
    for(int l=0;l<256;l++){ for(int i=0;i<4;i++) T[l][i]=rnd()&3; for(int b=0;b<4;b++) add(at(l,T[l],b)); }
    const long N=60000000; const double h=1.2,k=0.12; double tm=h; unsigned thr[16];
    for(long n=0;n<N;n++){ if((n&0xFFFF)==0){ tm=h*pow(k/h,(double)n/N); for(int d=0;d<16;d++) thr[d]=(unsigned)(exp(-d/tm)*4294967295.0); if((double)(clock()-t0)/CLOCKS_PER_SEC>lim) break; }
      if(rnd()%64){ int l=rnd()&255, i=rnd()&3, o=T[l][i], w=rnd()&3; if(o==w) continue; int e=unc,ka[4],kb[4]; for(int b=0;b<4;b++) del(ka[b]=at(l,T[l],b)); T[l][i]=w; if((rnd()&3)==0) { } for(int b=0;b<4;b++) add(kb[b]=at(l,T[l],b)); int d=unc-e; if(d>0&&(d>15||rnd()>thr[d])){ for(int b=0;b<4;b++) del(kb[b]); T[l][i]=o; for(int b=0;b<4;b++) add(ka[b]); } }
      else { int p=rnd()&3,G=rnd()&1,t=rnd()&3,s=rnd()&1,o=P[p][G][t][s],w=rnd()&7; if(o==w) continue; int e=unc; for(int l=0;l<256;l++) if((l>>(2*p+1)&1)==G&&T[l][p]==t) for(int b=0;b<4;b++) del(at(l,T[l],b)); P[p][G][t][s]=w; for(int l=0;l<256;l++) if((l>>(2*p+1)&1)==G&&T[l][p]==t) for(int b=0;b<4;b++) add(at(l,T[l],b));
        int d=unc-e; if(d>0&&(d>15||rnd()>thr[d])){ for(int l=0;l<256;l++) if((l>>(2*p+1)&1)==G&&T[l][p]==t) for(int b=0;b<4;b++) del(at(l,T[l],b)); P[p][G][t][s]=o; for(int l=0;l<256;l++) if((l>>(2*p+1)&1)==G&&T[l][p]==t) for(int b=0;b<4;b++) add(at(l,T[l],b)); } }
      if(unc<best){ best=unc; if(best==0){ printf("FOUND pairing %d\nP",q); for(int i=0;i<64;i++) printf(" %d",(&P[0][0][0][0])[i]); printf("\nT"); for(int l=0;l<256;l++) printf(" %d",T[l][0]|T[l][1]<<2|T[l][2]<<4|T[l][3]<<6); printf("\n"); return 0; } } }
    printf("pairing %d uncovered at end %d best %d\n",q,unc,best); fflush(stdout); }
  printf("pairing %d best %d\n",q,best); return 1; }
