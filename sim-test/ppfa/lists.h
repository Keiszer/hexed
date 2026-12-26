/* made-up lists for the test of attention over chosen rows: with LISTS pools a token, one from each equal part of the pools before it */
#ifndef LISTS
#define LISTS 0
#endif
static unsigned pick(unsigned pos, unsigned k) { const unsigned np = (pos + 1) / 4, a = k * np / (LISTS + !LISTS), b = (k + 1) * np / (LISTS + !LISTS); return a + ((pos / 5 * 2654435761u ^ k * 40503u) >> 7) % (b - a); }
static int sees(unsigned pos, unsigned row) { const unsigned np = (pos + 1) / 4; if (row > pos) return 0; if (!LISTS || np <= LISTS || row / 4 == np) return 1; for (unsigned k = 0; k < LISTS; k++) if (pick(pos, k) == row / 4) return 1; return 0; }
