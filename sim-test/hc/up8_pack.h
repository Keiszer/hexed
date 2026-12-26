/* 8192 x 256 Q8_0 rows (34-byte blocks) to the 753 strip layout, written from the layout text in sc3_qwen4_hc.c, not from the loader's packer. */
static void up8_pack(uint8_t *dst, const uint8_t *q) {
    for (int r = 0; r < 8192; r++) for (int t = 0; t < 8; t++) {
        uint8_t *s = dst + r / 32 * 8704; const uint8_t *b = q + (r * 8 + t) * 34; const int j = r % 32;
        for (int c = 0; c < 32; c++) s[t * 1024 + (c / 16 + c % 16 / 4 * 2) * 128 + 4 * j + c % 4] = b[2 + c];
        memcpy(s + 8192 + t * 64 + (j < 16 ? 4 * j : 4 * (j - 16) + 2), b, 2);
    }
}
