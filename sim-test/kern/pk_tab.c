#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
static int c2(int m){ return m==8?0:m==25?1:m==43?2:(abort(),0); }
static int c3(int m){ static const int v[8]={4,12,20,28,36,44,52,62}; for(int i=0;i<8;i++) if(v[i]==m) return i; abort(); }
int main(){ static uint8_t t[4][256]; for(int e=0;e<256;e++){ int p=(e&127)%64*2+((e&127)>>6)+(e&128);
  const uint8_t*g=(const uint8_t*)(iq2xxs_grid+e),*h=(const uint8_t*)(iq3xxs_grid+e);
  for(int j=0;j<8;j++) t[j>>2][p]|=c2(g[j])<<(2*(j&3)); t[2][p]=c3(h[0])|c3(h[1])<<4; t[3][p]=c3(h[2])|c3(h[3])<<4; }
 const char*n[4]={"pk_xxs_t0","pk_xxs_t1","pk_3xxs_t0","pk_3xxs_t1"};
 for(int k=0;k<4;k++){ printf("static const uint8_t __attribute__((aligned(128))) %s[256] = {",n[k]); for(int i=0;i<256;i++) printf("%s%d",i?",":"",t[k][i]); puts("};"); } }
