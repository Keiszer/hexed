// sha_test: with "sum KIND PLAIN" the hash of standard input, added in uneven pieces; sha_test.py compares with Python's hashlib.
#include "../sha.h"
#include <cstdio>
#include <vector>
#include <unistd.h>
int main(int, char ** v) {
    Sha s(v[1][0] == '1' ? Sha::SHA1 : Sha::SHA256, v[2][0] == '1'); std::vector<char> b(1 << 20); size_t k = 0; const size_t piece[] = { 1, 63, 64, 65, 1000, 4096, 1 << 20 };
    for (;;) { const ssize_t n = read(0, b.data(), piece[k++ % 7]); if (n <= 0) break; s.add(b.data(), (size_t) n); }
    puts(s.hex().c_str());
}
