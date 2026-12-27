// The same typed open-futures RCD as futures_typed.cpp, 1 or 2 merges ahead, for graphs of up to 1024 entities. g++ -O3 -march=native -fopenmp -shared -fPIC
// RCD(v) = [(new patterns after one merge v takes part in) + (new ones after two) / 2] / direct relations of v. Entities of one kind with the same relations are one.
#include <bits/stdc++.h>
using namespace std; typedef uint64_t u; const int W = 16, NM = W * 64 + 2;
struct B { u w[W]; bool operator==(const B& o) const { return !memcmp(w, o.w, sizeof w); } void set(int i) { w[i >> 6] |= 1ull << (i & 63); } void clr(int i) { w[i >> 6] &= ~(1ull << (i & 63)); } };
struct G { int n; B a[NM]; int k[NM]; };
static inline u mx(u x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31); }
template <class F> static inline void each(const B& b, int n, F f) { int m = (n + 63) >> 6; for (int j = 0; j < m; j++) { u l = b.w[j]; while (l) { f(j * 64 + __builtin_ctzll(l)); l &= l - 1; } } }
static void cp(G& h, const G& g) { h.n = g.n; memcpy(h.a, g.a, g.n * sizeof(B)); memcpy(h.k, g.k, g.n * sizeof(int)); }
static void del(G& g, int x) { int l = g.n - 1; B t = g.a[x]; each(t, g.n, [&](int y) { g.a[y].clr(x); }); if (x != l) { t = g.a[l]; each(t, g.n, [&](int y) { g.a[y].clr(l); g.a[y].set(x); }); g.a[x] = g.a[l]; g.k[x] = g.k[l]; } g.n--; }
static void red(G& g, int& v) { static thread_local vector<pair<u, int>> s; for (;;) { int n = g.n, m = (n + 63) >> 6; s.resize(n); for (int i = 0; i < n; i++) { u h = g.k[i] + 7; for (int j = 0; j < m; j++) if (g.a[i].w[j]) h += mx(g.a[i].w[j] + 0x9e3779b97f4a7c15ULL * (j + 1)); s[i] = {h, i}; }
    sort(s.begin(), s.end()); int x = -1; for (int i = 1; i < n; i++) if (s[i].first == s[i - 1].first && g.k[s[i].second] == g.k[s[i - 1].second] && g.a[s[i].second] == g.a[s[i - 1].second]) { x = s[i].second == v ? s[i - 1].second : s[i].second; break; }
    if (x < 0) return; int l = g.n - 1; del(g, x); if (v == l) v = x; } }
static u hs(const G& g, int v) { int n = g.n; static thread_local u c[NM], d[NM]; static thread_local vector<int> st, e; st.clear(); e.clear(); for (int i = 0; i < n; i++) { st.push_back(e.size()); each(g.a[i], n, [&](int y) { e.push_back(y); }); } st.push_back(e.size());
    for (int i = 0; i < n; i++) c[i] = mx(g.k[i] * 2 + (i == v) + 99); for (int r = 0; r < 7; r++) { for (int i = 0; i < n; i++) d[i] = mx(c[i] + 0x9e3779b97f4a7c15ULL); for (int i = 0; i < n; i++) { u s = 0; for (int j = st[i]; j < st[i + 1]; j++) s += d[e[j]]; c[i] = mx(d[i] * 3 + mx(s + 11)); } }
    u h = n; for (int i = 0; i < n; i++) h += mx(c[i] ^ 0x1234567ULL); return mx(h); }
// every graph reached by one merge of v with an entity of its kind; f(graph, merged node)
template <class F> static void step(const G& g, int v, G& h, F f) { for (int y = 0; y < g.n; y++) if (y != v && g.k[y] == g.k[v]) for (int go = 0; go < 4; go++) { cp(h, g); int m = h.n++; B ad; for (int j = 0; j < W; j++) ad.w[j] = h.a[v].w[j] | h.a[y].w[j]; h.a[m] = ad; h.k[m] = g.k[v]; each(ad, h.n, [&](int z) { h.a[z].set(m); });
        int a = max(v, y), b = min(v, y), mm = m; if (go >> (a == y) & 1) { int l = h.n - 1; del(h, a); if (mm == l) mm = a; } if (go >> (b == y) & 1) { int l = h.n - 1; del(h, b); if (mm == l) mm = b; } red(h, mm); f(h, mm); } }
static double rcd1(G& g, int v, int D) { red(g, v); int d = 0; each(g.a[v], g.n, [&](int) { d++; }); if (!d) return 0; static thread_local G h, h2; vector<u> N, N2; u h0 = hs(g, v);
    step(g, v, h, [&](G& x, int m) { u z = hs(x, m); if (z != h0) N.push_back(z); if (D > 1 && z != h0 && count(N.begin(), N.end(), z) == 1) step(x, m, h2, [&](G& w, int q) { N2.push_back(hs(w, q)); }); });
    auto un = [](vector<u>& a) { sort(a.begin(), a.end()); a.erase(unique(a.begin(), a.end()), a.end()); }; un(N); un(N2); double s = N.size(); if (D > 1) { size_t c = 0; for (u z : N2) if (z != h0 && !binary_search(N.begin(), N.end(), z)) c++; s += c / 2.; } return s / d; }
extern "C" void rcd_all_big(int n, const unsigned char* A, const int* kind, int q, const int* v, const int* p, int D, double* out) { static G g; g.n = n; memset(g.a, 0, sizeof g.a); for (int i = 0; i < n; i++) { g.k[i] = kind[i]; for (int j = 0; j < n; j++) if (A[i * (long)n + j]) g.a[i].set(j); }
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < q; i++) { static thread_local G h; cp(h, g); int x = v[i], y = p[i]; if (y >= 0) { B t = h.a[y]; each(t, n, [&](int z) { h.a[z].clr(y); if (z != x) { h.a[z].set(x); h.a[x].set(z); } }); memset(&h.a[y], 0, sizeof(B)); int l = n - 1; del(h, y); if (x == l) x = y; } out[i] = rcd1(h, x, D); } }
