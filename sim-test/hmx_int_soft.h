/* The integer products of sc3_pp_int.h in software, for the simulator, which has no matrix unit: the formula of ihmx/uhx.py, exact on the DSP. Counts results outside 16 bits. */
/* INT_SKIP(kt, row, strip): 1 for results that mean nothing (rows without a token, unused strips); they are not computed and come out as junk */
#ifndef INT_SKIP
#define INT_SKIP(kt, row, strip) 0
#endif
#ifndef INT_MULS
#define INT_MULS
#endif
static int64_t int_out(int64_t acc, int32_t word) { return acc * (1024 + (word & 1023)) >> (34 - (word >> 10 & 31)); } /* the scale word: an exponent and ten bits of mantissa */
static uint32_t clipped; static int32_t peak;
void hmx_int(uint8_t *out, const uint8_t *act, const uint8_t *w, const uint8_t *bank, uint32_t mt, uint32_t nt, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles(); INT_MULS;
    for (uint32_t m = 0; m < mt; m++) for (uint32_t r = 0; r < 32; r++) { const uint8_t *a = act + m * kt * 2048 + r * 64; int nz = 0; for (uint32_t k = 0; k < kt && !nz; k++) for (int c = 0; c < 64; c += 9) nz |= a[k * 2048 + c] ^ (c < 32 ? 0 : 0x80); 
        for (uint32_t n = 0; n < nt; n++) { HVX_Vector lo = Q6_V_vzero(), hi = lo; const uint8_t *v = w + n / 2 * kt * 2048 + n % 2 * 1024; const int32_t *b = (const int32_t *)(bank + n * 256);
            if (INT_SKIP(kt, m * 32 + r, n)) { for (int j = 0; j < 32; j++) ((uint16_t *)(out + (m * nt + n) * 2048) + r / 2 * 64 + (r & 1))[2 * j] = 0x7E7E; continue; }
            if (nz) for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 8; c++) { uint32_t l, u; memcpy(&l, a + k * 2048 + 4 * c, 4); memcpy(&u, a + k * 2048 + 32 + 4 * c, 4); const HVX_Vector q = ((const HVX_Vector *)(v + k * 2048))[c]; lo = Q6_Vw_vrmpyacc_VwVubVb(lo, Q6_V_vsplat_R(l), q); hi = Q6_Vw_vrmpyacc_VwVubVb(hi, Q6_V_vsplat_R(u), q); }
            int32_t L[32] __attribute__((aligned(128))), U[32] __attribute__((aligned(128))); *(HVX_Vector *)L = lo; *(HVX_Vector *)U = hi; uint16_t *q = (uint16_t *)(out + (m * nt + n) * 2048) + r / 2 * 64 + (r & 1);
            for (int j = 0; j < 32; j++) { int64_t s = nz ? int_out((int64_t)L[j] + 256 * ((int64_t)U[j] + b[32 + j]), b[j]) : 32768; if (s < 0 || s > 65535) { clipped++; s = s < 0 ? 0 : 65535; } const int32_t d = s > 32768 ? s - 32768 : 32768 - s; if (d > peak) peak = d; q[2 * j] = (uint16_t)s; } } }
    soft += hexagon_sim_read_pcycles() - t0; }
#ifdef INT_TWICE
/* sc3_pp_fa_int.inc: one row of tiles, pairs of strips, each strip's results with two banks; rows from INT_ROWS on mean nothing */
void hmx_twice(uint8_t *out, const uint8_t *act, const uint8_t *wgt, uint32_t wstep, const uint8_t *bank, uint32_t pairs, uint32_t kt) { const unsigned long long t0 = hexagon_sim_read_pcycles();
    for (uint32_t n = 0; n < 2 * pairs; n++) for (uint32_t r = 0; r < 32; r++) { const uint8_t *a = act + r * 64, *v = wgt + n / 2 * (size_t)wstep + n % 2 * 1024; HVX_Vector lo = Q6_V_vzero(), hi = lo; if (r < INT_ROWS) for (uint32_t k = 0; k < kt; k++) for (int c = 0; c < 8; c++) { uint32_t l, u; memcpy(&l, a + k * 2048 + 4 * c, 4); memcpy(&u, a + k * 2048 + 32 + 4 * c, 4); if (!(l | u)) continue; const HVX_Vector q = ((const HVX_Vector *)(v + k * 2048))[c]; lo = Q6_Vw_vrmpyacc_VwVubVb(lo, Q6_V_vsplat_R(l), q); hi = Q6_Vw_vrmpyacc_VwVubVb(hi, Q6_V_vsplat_R(u), q); }
        int32_t L[32] __attribute__((aligned(128))), U[32] __attribute__((aligned(128))); *(HVX_Vector *)L = lo; *(HVX_Vector *)U = hi;
        for (int c = 0; c < 2; c++) { const int32_t *b = (const int32_t *)(bank + n / 2 * 1024 + (n % 2 * 2 + c) * 256); uint16_t *q = (uint16_t *)(out + (2 * n + c) * 2048) + r / 2 * 64 + (r & 1); for (int j = 0; j < 32; j++) { int64_t s = int_out((int64_t)L[j] + 256 * ((int64_t)U[j] + b[32 + j]), b[j]); if (s < 0 || s > 65535) { if (n < 8) twice_clipped[c]++; s = s < 0 ? 0 : 65535; } q[2 * j] = (uint16_t)s; } } }
    soft += hexagon_sim_read_pcycles() - t0; }
#endif
