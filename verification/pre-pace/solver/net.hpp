// 学出来的局面价值：一层查表相加 + 一个小网络。只用屏幕上看得见的信息（外加猜出来的牌位）。
//
// 估的是“点完一张、还没看到底下露出什么”那一刻的价值，所以比较几种走法时不会偷看到暗牌。权重在 net.bin 里，由 train.cpp
// 自己跟自己玩几百万局学出来；改了这里的特征就要重新练。
#pragma once
#include <cstdio>
#include <memory>
#include "core.hpp"

namespace sheep {

struct Net {
  static constexpr int D = 64, H = 32, K = 32, OUT = 4;              // OUT：0 = -(还差几个道具)，1 = 0.5^差几个，2 = 不再缺道具的概率，3 = 选这一步的倾向（softmax 之前）
  static constexpr int HB = 10;                                       // 高度分几档
  static constexpr int TYPE = 0, OPEN = TYPE + 3 * 5 * 3 * 3 * 8 * 2, COVER = OPEN + HB * 4, LEFT = COVER + 2 * 2 * HB, NOPEN = LEFT + 80, BAR = NOPEN + 48, NOUT = BAR + 7 * 4 * 2 * 2, REL1 = NOUT + 16, REL2 = REL1 + 13 * 13, COVER2 = REL2 + 15 * 13, OPEN2 = COVER2 + 2 * 2 * HB, TIP = OPEN2 + 8 * 5 * 4, BEST = TIP + 16, ROWS = BEST + 20;
  alignas(64) float emb[ROWS][D], b0[D], w1[D][H], b1[H], w2[H][K], b2[K], w3[OUT][K], b3[OUT];
  static constexpr size_t SIZE = size_t(ROWS) * D + D + H * D + H + K * H + K + OUT * K + OUT;
  float* raw() { return &emb[0][0]; }

  // y += x 乘 w。四行一组算完再加，免得每一步都等上一步
  template <int N, int M> static void layer(const float* x, const float (&w)[N][M], float* y) {
    for (int e = 0; e < N; e += 4) { const float a = x[e], b = x[e + 1], c = x[e + 2], d = x[e + 3]; const float *p = w[e], *q = w[e + 1], *r = w[e + 2], *s = w[e + 3]; for (int j = 0; j < M; j++) y[j] += (a * p[j] + b * q[j]) + (c * r[j] + d * s[j]); }
  }

  struct Trace { float a[D], h[H], k[K], y[OUT]; };
  // acc 是各行之和，y 是各个输出（1、2 还没过 sigmoid）
  void run(const float* acc, Trace& t) const {
    for (int e = 0; e < D; e++) t.a[e] = std::max(0.f, acc[e] + b0[e]);
    float h[H], k[K]; std::memcpy(h, b1, sizeof h); std::memcpy(k, b2, sizeof k);
    layer<D, H>(t.a, w1, h);
    for (int j = 0; j < H; j++) t.h[j] = std::max(0.f, h[j]);
    layer<H, K>(t.h, w2, k);
    for (int j = 0; j < K; j++) t.k[j] = std::max(0.f, k[j]);
    for (int o = 0; o < OUT; o++) { float s = b3[o]; for (int j = 0; j < K; j++) s += w3[o][j] * t.k[j]; t.y[o] = s; }
    t.y[3] += acc[D - 1];             // 选择的倾向还有一条直接相加的通路，学得快
  }
  void out(const float* acc, float* y) const { Trace t; run(acc, t); std::memcpy(y, t.y, sizeof t.y); }

  static constexpr float TAG = 20261224.f;
  bool load(const char* file) {
    FILE* f = fopen(file, "rb"); if (!f) return false; std::vector<float> all(SIZE + 2); size_t n = fread(all.data(), 4, SIZE + 2, f); fclose(f);
    if (n == SIZE + 1 && all[0] == TAG) { std::memcpy(raw(), all.data() + 1, 4 * SIZE); return true; }
    return false;
  }
};

struct Rows { int16_t id[512]; int n = 0; void add(int r) { if (n < 512) id[n++] = int16_t(r); } void drop(int r) { for (int k = n - 1; k >= 0; k--) if (id[k] == r) { id[k] = id[--n]; return; } } };

// 给一个局面里的每种走法打分
struct Eye {
  const Net* net; int types; uint8_t hb[MAXN + 1], load[MAXN + 1];  // hb：高度分档；load：底下总共压着多少张 × 直接压着几张
  float tip[MAXN + MAXT + 1], best = 0;             // 快速策略给每种走法的分数，以及其中最高的
  int8_t hid[MAXT];                                 // 每种图案没露过面的张数（估计），分 8 档
  Rows base; float acc[Net::D];
  int16_t list[MAXT][24]; int8_t many[MAXT];        // 每种图案能点的牌（只算牌堆里的）
  int nopen = 0; int8_t near[MAXT];                 // near：再点一张就露出来、又认得出的，每种图案几张
  struct Rel { int16_t u, a, b, row; } rel[96]; int nrel = 0;  // 再搬一两张就露出来的牌 u，以及压着它的 a（和 b；-1 = 没有）
  uint8_t kc[MAXT + 1], cc[MAXT + 1];               // 每种图案的处境：槽里几张 × 能点几张；清掉一张要付出的代价。最后一格是“不认得”
  explicit Eye(const Net* n, const Board& b, int types) : net(n), types(types) { setBoard(b); }
  void setBoard(const Board& b) { std::copy(b.hb.begin(), b.hb.end(), hb); std::copy(b.load.begin(), b.load.end(), load); }

  // c 槽里几张，a 能点的几张，p 再点一张就露出来的几张，q 压得更深但看得见的几张，h 没露过面的大约几张，o 移出的几张
  static int typeRow(int c, int a, int p, int q, int h, int o) { return Net::TYPE + ((((c * 5 + std::min(a, 4)) * 3 + std::min(p, 2)) * 3 + std::min(q, 2)) * 8 + h) * 2 + (o > 0); }
  static int openRow(int h, int cls) { return Net::OPEN + h * 4 + cls; }                     // cls：同图案能凑到 1/2/3+ 张；3 = 刚露出，还不知道是什么
  static int open2Row(int load, int cls) { return Net::OPEN2 + load * 4 + cls; }
  static int tipRow(float gap) { static constexpr float AT[15] = {0.05f, 0.25f, 0.5f, 0.75f, 1, 1.5f, 2, 2.5f, 3, 4, 5, 6.5f, 8, 11, 15}; int k = 0; while (k < 15 && gap > AT[k]) k++; return Net::TIP + k; }  // 比最高分低多少
  static int bestRow(float top) { return Net::BEST + std::clamp(int(top / 2 + 6), 0, 19); }
  static int spot(int i) { return i < 0 ? MAXN - 1 - i : i; }
  static int coverRow(int blk, int vis, int h) { return blk <= 2 ? Net::COVER + ((blk - 1) * 2 + vis) * Net::HB + h : Net::COVER2 + ((std::min(blk, 4) - 3) * 2 + vis) * Net::HB + h; }
  static int leftRow(int n) { return Net::LEFT + std::min((n + 3) / 4, 79); }
  static int nopenRow(int n) { return Net::NOPEN + std::min(n, 47); }
  static int barRow(int slot, int mv, int sh, int un) { return Net::BAR + ((slot * 4 + std::min(mv, 3)) * 2 + (sh > 0)) * 2 + (un > 0); }
  static uint8_t kind(int c, int a) { return uint8_t(c * 4 + std::min(a, 3)); }
  static uint8_t cost(int c, int a) { return uint8_t(c == 2 ? 0 : c + a >= 3 ? 2 - c : 3); }                              // 0/1/2：点它再点几张就能消掉；3：凑不齐，要占一格
  static int oneRow(int blocker, int self) { return Net::REL1 + blocker * 13 + self; }                                   // 只被一张压着
  static int twoRow(int x, int y, int self) { if (x > y) std::swap(x, y); return Net::REL2 + (y * (y + 1) / 2 + x) * 13 + self; }  // 被两张压着；4 = 自己也被压着，或者不认得
  static int noutRow(int n) { return Net::NOUT + std::min(n, 15); }
  static int cls(int c, int a) { return std::clamp(c + a, 1, 3) - 1; }

  // 每种图案还有几张没露过面：总组数知道，但不知道哪几种多一组，所以是估计
  void hidden(const Sim& s) {
    int G = 0; for (int t = 0; t < types; t++) G += s.tot[t]; G /= 3; int B = G / types, X = G % types, K = 0;
    for (int t = 0; t < types; t++) K += s.tot[t] - s.d.uns[t] > 3 * B;
    float extra = K >= types ? 0.f : 3.f * float(std::max(0, X - K)) / float(types - K);
    for (int t = 0; t < types; t++) {
      int seen = s.tot[t] - s.d.uns[t]; float h = seen > 3 * B ? float(std::max(0, 3 * B + 3 - seen)) : float(3 * B - seen) + extra;
      if (seen > 3 * B + 3) h = float((3 - seen % 3) % 3);
      hid[t] = int8_t(h < 0.5f ? 0 : h < 1.5f ? 1 : h < 2.5f ? 2 : h < 3.5f ? 3 : h < 5.f ? 4 : h < 7.f ? 5 : h < 10.f ? 6 : 7);
    }
  }

  static void add(float* a, const float* r) { for (int k = 0; k < Net::D; k++) a[k] += r[k]; }
  static void sub(float* a, const float* r) { for (int k = 0; k < Net::D; k++) a[k] -= r[k]; }

  void look(const Sim& s) {
    const auto& d = s.d; base.n = 0; hidden(s); std::memset(many, 0, sizeof many);
    std::memset(near, 0, sizeof near); nrel = 0;
    for (int t = 0; t < types; t++) kc[t] = kind(d.cnt[t], d.fr[t]), cc[t] = cost(d.cnt[t], d.fr[t]);
    kc[MAXT] = 12; cc[MAXT] = 4;
    int16_t on[MAXN]; int m = d.nopen; std::memcpy(on, d.open, size_t(m) * 2); if (d.held >= 0) on[m++] = int16_t(d.held);  // 刚撤回的那张这一步不能选，但它在场上
    for (int k = 0; k < m; k++) { int i = on[k], t = d.type[i]; if (many[t] < 24) list[t][many[t]++] = int16_t(i); const int c = cls(d.cnt[t], d.fr[t]); base.add(openRow(hb[i], c)); base.add(open2Row(load[i], c)); }
    best = -1e30f; s.scores([&](int i, float v) { tip[spot(i)] = v; best = std::max(best, v); });
    // 还差一两张就露出来的牌
    const int16_t* flat = s.b.under.flat.data(); const int* from = s.b.under.start.data();
    static thread_local uint32_t mark[MAXN], stamp = 0; stamp++;
    for (int k = 0; k < m; k++) for (int e = from[on[k]]; e < from[on[k] + 1]; e++) { int u = flat[e]; if (mark[u] != stamp) { mark[u] = stamp; base.add(coverRow(d.blk[u], d.vis[u], hb[u])); near[int(d.type[u])] += d.blk[u] == 1 && d.vis[u]; if (d.blk[u] <= 2 && nrel < 96) {
      Rel& r = rel[nrel++]; r.u = int16_t(u); r.a = on[k]; r.b = -1; if (d.blk[u] == 2) for (auto& o : s.b.over[size_t(u)]) if (o.id != r.a && (d.blk[o.id] || d.where[o.id] >= 0)) r.b = o.id;
      base.add(r.row = int16_t(relRow(d, r, kc, cc))); } } }
    for (int t = 0; t < types; t++) base.add(typeRow(d.cnt[t], d.fr[t], near[t], d.pk[t] - near[t], hid[t], d.out[t]));
    base.add(leftRow(d.left)); base.add(nopenRow(nopen = m)); base.add(barRow(d.slot, d.moves, d.shuffles, d.undos)); base.add(noutRow(d.nout)); base.add(bestRow(best));
    std::memset(acc, 0, sizeof acc); for (int k = 0; k < base.n; k++) add(acc, net->emb[base.id[k]]);
  }

  int relRow(const Sim::Data& d, const Rel& r, const uint8_t* kc, const uint8_t* cc) const {
    const int self = d.vis[r.u] ? kc[int(d.type[r.u])] : 12;
    return r.b < 0 ? oneRow(kc[int(d.type[r.a])], self) : twoRow(cc[int(d.type[r.a])], d.blk[r.b] ? 4 : cc[int(d.type[r.b])], self);
  }

  // 点第 i 张（或点回移出的 -1-i）之后，哪些行变了。minus/plus 各记一张表
  void change(const Sim& s, int i, Rows& minus, Rows& plus) const {
    const auto& d = s.d; minus.n = plus.n = 0; const int t = i < 0 ? -1 - i : d.type[i];
    int touched[16], nt = 0; int8_t c1[16], a1[16], p1[16], q1[16];  // 状态变了的图案
    auto at = [&](int q) { for (int k = 0; k < nt; k++) if (touched[k] == q) return k; touched[nt] = q; c1[nt] = d.cnt[q]; a1[nt] = d.fr[q]; p1[nt] = near[q]; q1[nt] = int8_t(d.pk[q] - near[q]); return nt++; };
    int k0 = at(t), slot = d.slot + 1, nopen = this->nopen, nout = d.nout; bool hit = d.cnt[t] == 2; c1[k0] = hit ? 0 : int8_t(c1[k0] + 1); a1[k0]--; if (hit) slot -= 3;
    int fresh[16], nf = 0;
    if (i >= 0) {
      nopen--; const int16_t* flat = s.b.under.flat.data(); const int* from = s.b.under.start.data();
      for (int e = from[i]; e < from[i + 1]; e++) {
        int u = flat[e], q = d.type[u];
        minus.add(coverRow(d.blk[u], d.vis[u], hb[u]));
        if (d.blk[u] == 1) { nopen++; if (d.vis[u] && nt < 15) { int k = at(q); p1[k]--; a1[k]++; if (nf < 16) fresh[nf++] = u; } else plus.add(openRow(hb[u], 3)), plus.add(open2Row(load[u], 3)); }
        else { plus.add(coverRow(d.blk[u] - 1, d.vis[u], hb[u])); if (d.blk[u] == 2 && d.vis[u] && nt < 15) { int k = at(q); q1[k]--; p1[k]++; } }
      }
    } else nout--;
    for (int k = 0; k < nt; k++) {
      int q = touched[k], o = d.out[q] - (i < 0 && q == t), was = cls(d.cnt[q], d.fr[q]), now = cls(c1[k], a1[k]);
      int r0 = typeRow(d.cnt[q], d.fr[q], near[q], d.pk[q] - near[q], hid[q], d.out[q]), r1 = typeRow(c1[k], a1[k], p1[k], q1[k], hid[q], o);
      if (r0 != r1) { minus.add(r0); plus.add(r1); }
      if (was != now) for (int m = 0; m < many[q]; m++) { int j = list[q][m]; if (j != i) { minus.add(openRow(hb[j], was)); plus.add(openRow(hb[j], now)); minus.add(open2Row(load[j], was)); plus.add(open2Row(load[j], now)); } }
      if (q == t && i >= 0) minus.add(openRow(hb[i], was)), minus.add(open2Row(load[i], was));
      for (int m = 0; m < nf; m++) if (d.type[fresh[m]] == q) plus.add(openRow(hb[fresh[m]], now)), plus.add(open2Row(load[fresh[m]], now));
    }
    uint8_t k2[MAXT + 1], c2[MAXT + 1]; std::memcpy(k2, kc, sizeof k2); std::memcpy(c2, cc, sizeof c2); for (int k = 0; k < nt; k++) { k2[touched[k]] = kind(c1[k], a1[k]); c2[touched[k]] = cost(c1[k], a1[k]); }
    for (int k = 0; k < nrel; k++) {
      const Rel& r = rel[k]; int row;
      if (i >= 0 && (r.a == i || r.b == i)) {
        minus.add(r.row); if (r.b < 0) continue;     // 露出来了
        const int j = r.a == i ? r.b : r.a; if (d.blk[j]) continue; row = oneRow(k2[int(d.type[j])], d.vis[r.u] ? k2[int(d.type[r.u])] : 12); plus.add(row); continue;
      }
      if (i >= 0 && r.b >= 0 && d.blk[r.b] == 1) { bool now = false; for (auto& o : s.b.over[size_t(r.b)]) now = now || o.id == i; if (now) { row = twoRow(c2[int(d.type[r.a])], d.vis[r.b] ? c2[int(d.type[r.b])] : 4, d.vis[r.u] ? k2[int(d.type[r.u])] : 12); if (row != r.row) { minus.add(r.row); plus.add(row); } continue; } }
      row = relRow(d, r, k2, c2); if (row != r.row) { minus.add(r.row); plus.add(row); }
    }
    if (i >= 0) for (int u : s.b.under[size_t(i)]) if (d.blk[u] == 3) {  // 从三张压着变成两张
      int o[2] = {-1, -1}, m = 0; for (auto& q : s.b.over[size_t(u)]) if (q.id != i && m < 2 && (d.blk[q.id] || d.where[q.id] >= 0)) o[m++] = q.id;
      auto cl = [&](int j) { return j < 0 || d.blk[j] ? 4 : int(c2[int(d.type[j])]); }; plus.add(twoRow(cl(o[0]), cl(o[1]), d.vis[u] ? k2[int(d.type[u])] : 12));
    }
    auto swap = [&](int a, int b) { if (a != b) { minus.add(a); plus.add(b); } };
    swap(leftRow(d.left), leftRow(d.left - (i >= 0))); swap(nopenRow(this->nopen), nopenRow(nopen)); swap(noutRow(d.nout), noutRow(nout));
    swap(barRow(d.slot, d.moves, d.shuffles, d.undos), barRow(slot, d.moves, d.shuffles, d.undos));
    plus.add(tipRow((best - tip[spot(i)]) / 4));
  }

  void after(const Sim& s, int i, Rows& r) const { Rows minus, plus; change(s, i, minus, plus); r = base; for (int k = 0; k < minus.n; k++) r.drop(minus.id[k]); for (int k = 0; k < plus.n; k++) r.add(plus.id[k]); }

  void value(const Sim& s, int i, float* y) const {
    Rows minus, plus; change(s, i, minus, plus); float a[Net::D]; std::memcpy(a, acc, sizeof a);
    for (int k = 0; k < minus.n; k++) sub(a, net->emb[minus.id[k]]);
    for (int k = 0; k < plus.n; k++) add(a, net->emb[plus.id[k]]);
    net->out(a, y);
  }

  // f(走法)：现在能点、又不会输的牌。能消除时只考虑消除。返回有几种，0 = 走不下去
  template <class F> static int legal(const Sim& s, int types, F f) {
    const auto& d = s.d; bool hit = false; for (int t = 0; t < types; t++) hit |= d.cnt[t] == 2 && d.fr[t] > 0;
    if (!hit && d.slot >= CAP - 1) return 0;
    int n = 0; uint64_t seen = 0;                    // 下面没有牌的，同图案只算一张
    for (int k = 0; k < d.nopen; k++) {
      int i = d.open[k], t = d.type[i]; if (hit && d.cnt[t] != 2) continue;
      if (s.b.under.start[i] == s.b.under.start[i + 1]) { if (seen >> t & 1) continue; seen |= 1ull << t; }
      n++; f(i);
    }
    if (d.nout) for (int t = 0; t < types; t++) if (d.out[t] && (!hit || d.cnt[t] == 2) && !(seen >> t & 1)) { n++; f(-1 - t); }
    return n;
  }
};

}  // namespace sheep
