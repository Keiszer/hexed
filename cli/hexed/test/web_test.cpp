// web_test: which addresses count as public, and which names a list of sites allows.
#include "../sandbox.h"
#include <arpa/inet.h>
#include <cstdio>
#include <ifaddrs.h>
#include <netinet/in.h>
using namespace hexed;
static bool open_to(const char * a) { sockaddr_in f = {}; sockaddr_in6 s = {}; f.sin_family = AF_INET; s.sin6_family = AF_INET6; return inet_pton(AF_INET, a, &f.sin_addr) == 1 ? is_public_address(&f) : inet_pton(AF_INET6, a, &s.sin6_addr) == 1 ? is_public_address(&s) : (printf("bad test %s\n", a), false); }
int main() {
    int bad = 0, n = 0; const auto check = [&](bool ok, const char * what) { n++; if (!ok) { bad++; printf("FAIL %s\n", what); } };
    for (const char * a : { "8.8.8.8", "1.1.1.1", "172.15.0.1", "172.32.0.1", "192.167.1.1", "100.63.0.1", "100.128.0.1", "223.255.255.1", "2606:4700::1111", "2a00:1450::1", "2001:4860::8888" }) check(open_to(a), a);
    for (const char * a : { "0.0.0.0", "10.0.0.1", "10.255.255.255", "100.64.0.1", "100.127.255.255", "127.0.0.1", "127.9.9.9", "169.254.169.254", "172.16.0.1", "172.31.255.255", "192.168.0.1", "192.168.178.1", "192.0.0.1", "198.18.0.1", "224.0.0.1", "239.1.1.1", "240.0.0.1", "255.255.255.255", "::", "::1", "::ffff:192.168.1.1", "::ffff:8.8.8.8", "fe80::1", "fc00::1", "fd12:3456::1", "ff02::1", "64:ff9b::c0a8:101", "2002:c0a8:101::1", "2001:0:1::1" }) check(!open_to(a), a);
    ifaddrs * l = nullptr; if (!getifaddrs(&l)) { for (ifaddrs * i = l; i; i = i->ifa_next) if (i->ifa_addr && (i->ifa_addr->sa_family == AF_INET || i->ifa_addr->sa_family == AF_INET6)) check(!is_public_address(i->ifa_addr), "one of our own addresses"); freeifaddrs(l); }
    const WebFilter f({ "github.com", "docs.rs" }, [](const std::string &) {}), all({ "*" }, [](const std::string &) {}), none({}, [](const std::string &) {});
    for (const char * h : { "github.com", "api.github.com", "a.b.github.com", "docs.rs" }) { check(f.allowed(h) && all.allowed(h) && !none.allowed(h), h); }
    for (const char * h : { "evilgithub.com", "github.com.evil.org", "github.comx", "com", "", ".", ".github.com", "github.com.", "1.2.3.4", "0x7f.1", "[::1]", "::1", "localhost", "*", "github.com/", "a@github.com", "git hub.com", "xn--", "GITHUB.COM", "github..com" }) check(!f.allowed(h), h);
    for (const char * h : { "1.2.3.4", "localhost", "127.1", "2130706433", "[fe80::1]", "" }) check(!all.allowed(h), h);
    printf("%d of %d checks pass\n", n - bad, n); return bad != 0;
}
