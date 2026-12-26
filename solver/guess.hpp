// 猜看不见的部分：由眼前的牌和已经拿走的牌，推出下面可能还有哪些位置。
//
// 实机上不知道布局，但近期每天的第二关都是同一个套路（规律来自 6 份公开的真实牌位）：
//   - 直接压着的两张牌必定只差一层，所以由压盖关系就能推出每张牌在第几层；
//   - 上面是几层大片，每层的牌都对齐同一套格子，刚好盖住下一层。大片是一块一块的，一个位置有没有牌多半和旁边一样；
//   - 下面是塔，一共 12 摞，两种小图形交替叠 19 层：某个位置有一张，隔一层的同一位置就还有一张；
//   - 两侧有三层左右的小堆：第三层和第一层一样，中间一层夹在空当里，开局时常被完全盖住；
//   - 正下方有两摞盲堆，数得出张数。小堆和盲堆底下都没有主堆的牌。
// 开局时往往有很多种结构都说得通，所以一次编几十种，由树搜索一起考虑。
#pragma once
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(SHEEP_PORTABLE)
#define SHEEP_GRID_NEON 1
#include <arm_neon.h>
#else
#define SHEEP_GRID_NEON 0
#include <bit>
#endif
#include <map>
#include <set>
#include "core.hpp"

namespace sheep {

constexpr int COLUMNS = 12;    // 塔一共几摞
constexpr int TOWER = 19;      // 塔有几层
constexpr int BLOCK = 12;      // 连在一起的牌有这么多张，就算主堆的一块
constexpr double MAIN = 0.6;   // 大关里主堆至少占见过的牌的这么多。真实牌位开局时最少的一份占 65%
constexpr int FAR = 1000;      // x 从这里开始的不是牌堆，是移出后叠在一起的牌

// 只凭屏幕能知道的信息
struct View {
  std::vector<Pos> pos;          // 认出位置的牌；z 只要求压在上面的更大
  std::vector<int> type;         // UNKNOWN = 认不出图案
  std::vector<int> pile;         // 盲堆顶牌下面还有几张；0 = 不是盲堆，-1 = 确定下面没有别的牌
  std::vector<char> lit;         // 1 = 亮的，现在就能点；0 = 暗的，上面一定还压着东西
  std::vector<Pos> past;         // 已经拿走的牌原来的位置，z 的要求同上
  std::vector<int> pastType;     // 它们的图案，可以不写
  std::vector<std::array<int, 2>> fog;  // 看得出有暗牌、但认不出是哪张的地方，每处是四分之一张（4×4 个单位）的左上角
  std::vector<int> bar;
  std::array<int, MAXT> out{}, cleared{};
  int hidden = -1;               // 除了上面这些（含盲堆里数得出的），还有多少张看不见的牌；-1 = 不知道，按套路推算
  int moves = 0, shuffles = 0, undos = 0;
  int last = -1, lastType = UNKNOWN;  // past 里哪一张是刚拿走、还在槽里的，以及它的图案；撤回就是把它放回去。-1 = 没有
  int held = -1;                 // pos 里哪一张是刚撤回的，下一步先不选它；-1 = 没有
  bool mixed = false;            // 洗过牌
};

// 同一局的总张数不随点击而变。估计界面上的余量时，在“总张数”上融合前后帧，
// 不直接平均剩余张数。越接近看清全部的时刻，越相信当前的证据。这个读数不参与
// 发牌和选牌，以免上次猜错的数字在以后的模拟里反复给自己加分。
struct Progress {
  double total = 0;
  int used = 0;

  double update(const View& v, double raw) {
    if (v.hidden >= 0) { *this = {}; return raw; }
    auto count = v.cleared;
    for (int t : v.bar) ++count[size_t(t)];
    int taken = 0;
    for (int t = 0; t < MAXT; t++) { count[t] += v.out[t]; taken += count[t]; }
    int seen = taken + int(v.pos.size());
    for (int n : v.pile) seen += std::max(0, n);
    for (int t : v.type) if (t >= 0) ++count[size_t(t)];
    int groups = 0;
    for (int n : count) groups += (n + 2) / 3;
    const int minimum = 3 * std::max(groups, (seen + 2) / 3);
    const double now = taken + raw;
    if (now < 40 || now > MAXN || minimum > MAXN) { *this = {}; return raw; }
    // 前后相差约 28 张时上次估计的权重减半。若还需猜的牌不到 64 张则加速更新。
    const double weight = total > 0 && taken + 1 >= used ?
        std::exp(-std::max(1, taken - used) / 40.) * std::clamp((now - seen) / 64., 0., 1.) : 0;
    total = std::max(double(minimum), now + weight * (total - now));
    used = taken;
    return std::max(double(minimum), 3 * std::round(total / 3)) - taken;
  }
};

// 主堆的牌都对齐 4 个单位的格子，一层就是一张位图
struct Grid {
  static constexpr int ROWS = 28; std::array<uint32_t, ROWS> r{};
  static bool on(int x, int y) { return x >= -8 && x <= 64 && y >= -8 && y < 4 * ROWS - 8 && !(x & 3) && !(y & 3); }
  bool get(int x, int y) const { return r[size_t((y + 8) / 4)] >> ((x + 8) / 4) & 1; }
  void set(int x, int y) { r[size_t((y + 8) / 4)] |= 1u << ((x + 8) / 4); }
  void clear(int x, int y) { r[size_t((y + 8) / 4)] &= ~(1u << ((x + 8) / 4)); }
  int count() const { int n = 0; for (uint32_t m : r) n += __builtin_popcount(m); return n; }
  // 斜着扩一圈：每张牌上面一层的四个角
  Grid spread() const { Grid o; for (int k = 0; k < ROWS; k++) { uint32_t m = (k ? r[size_t(k - 1)] : 0) | (k + 1 < ROWS ? r[size_t(k + 1)] : 0); o.r[size_t(k)] = m << 1 | m >> 1; } return o; }
  // 上一层和这一层错开半张的方式：0 斜着，1 横着，2 竖着，3 随便（八个方向都行）
  Grid cover(int way) const {
    if (way == 0) return spread();
    if (way == 3) { Grid o = around(); for (int k = 0; k < ROWS; k++) o.r[size_t(k)] &= ~r[size_t(k)]; return o; }
    Grid o; for (int k = 0; k < ROWS; k++) o.r[size_t(k)] = way == 1 ? r[size_t(k)] << 1 | r[size_t(k)] >> 1 : (k ? r[size_t(k - 1)] : 0) | (k + 1 < ROWS ? r[size_t(k + 1)] : 0);
    return o;
  }
  // 四种错开方式一次算好，和 cover(0..3) 一样
  void covers(std::array<Grid, 4>& o) const {
    uint32_t a[ROWS + 2]; a[0] = a[ROWS + 1] = 0; std::memcpy(a + 1, r.data(), sizeof r);
#if SHEEP_GRID_NEON
    for (size_t k = 0; k < ROWS; k += 4) {
      const uint32x4_t c = vld1q_u32(a + k + 1), m = vorrq_u32(vld1q_u32(a + k), vld1q_u32(a + k + 2)), x = vorrq_u32(vshlq_n_u32(m, 1), vshrq_n_u32(m, 1)), y = vorrq_u32(vshlq_n_u32(c, 1), vshrq_n_u32(c, 1));
      vst1q_u32(&o[0].r[k], x); vst1q_u32(&o[1].r[k], y); vst1q_u32(&o[2].r[k], m); vst1q_u32(&o[3].r[k], vbicq_u32(vorrq_u32(vorrq_u32(m, x), y), c));
    }
#else
    for (size_t k = 0; k < ROWS; ++k) {
      const uint32_t c = a[k+1], m = a[k] | a[k+2];
      const uint32_t x = (m << 1) | (m >> 1), y = (c << 1) | (c >> 1);
      o[0].r[k]=x; o[1].r[k]=y; o[2].r[k]=m; o[3].r[k]=(x | y | m) & ~c;
    }
#endif
  }
  // 这张图是“确定没有牌”的位置。哪些牌要是在下一层，上面该盖着它的地方几乎全空着
  Grid most(int way) const {
    Grid o; if (way == 3) way = 0;
    for (int k = 0; k < ROWS; k++) {
      const uint32_t a = k ? r[size_t(k - 1)] : 0, b = k + 1 < ROWS ? r[size_t(k + 1)] : 0, c = r[size_t(k)];
      if (way == 1) o.r[size_t(k)] = c << 1 & c >> 1; else if (way == 2) o.r[size_t(k)] = a & b;
      else { const uint32_t p = a << 1, q = a >> 1, u = b << 1, v = b >> 1; o.r[size_t(k)] = (p & q & (u | v)) | (u & v & (p | q)); }
    }
    return o;
  }
  // 左右翻过来（x 变成 56 - x）
  Grid flip() const { Grid o; for (int k = 0; k < ROWS; k++) { uint32_t m = r[size_t(k)], f = 0; for (int c = 0; c <= 18; c++) f |= (m >> c & 1) << (18 - c); o.r[size_t(k)] = f; } return o; }
  // 和已有的牌部分重叠的位置：同一层里不可能再有牌
  Grid around() const { Grid o; for (int k = 0; k < ROWS; k++) { uint32_t m = (k ? r[size_t(k - 1)] : 0) | (k + 1 < ROWS ? r[size_t(k + 1)] : 0), c = r[size_t(k)]; o.r[size_t(k)] = m | m << 1 | m >> 1 | c << 1 | c >> 1; } return o; }
  template <class F> static Grid mix(const Grid& a, const Grid& b, F f) { Grid o; for (int k = 0; k < ROWS; k++) o.r[size_t(k)] = f(a.r[size_t(k)], b.r[size_t(k)]); return o; }
  template <class F> void each(F f) const { for (int k = 0; k < ROWS; k++) for (uint32_t m = r[size_t(k)]; m; m &= m - 1) f(__builtin_ctz(m) * 4 - 8, k * 4 - 8); }
};
inline Grid operator&(const Grid& a, const Grid& b) { return Grid::mix(a, b, [](uint32_t p, uint32_t q) { return p & q; }); }
inline Grid operator|(const Grid& a, const Grid& b) { return Grid::mix(a, b, [](uint32_t p, uint32_t q) { return p | q; }); }
inline Grid operator-(const Grid& a, const Grid& b) { return Grid::mix(a, b, [](uint32_t p, uint32_t q) { return p & ~q; }); }

struct Place { int x, y; };
// 塔由 4 个单元组成。每个单元是“一张”和夹着它的“两张”，一层放“一张”、一层放“两张”，交替着叠。
// SHAPE：“两张”相对“一张”的位置；也有四个角里占三个的（最后四种），那就是“三张”。左右翻（FLIP）、转半圈（TURN）、上下翻（TIP）以后还是这几种
constexpr int KINDS = 12, NIL = 99;
constexpr int SHAPE[KINDS][6] = {{4, 0, -4, 0, NIL, 0}, {4, -4, -4, 4, NIL, 0}, {4, 4, -4, -4, NIL, 0}, {0, 4, 0, -4, NIL, 0}, {-4, -4, 4, -4, NIL, 0}, {-4, 4, 4, 4, NIL, 0}, {-4, -4, -4, 4, NIL, 0}, {4, -4, 4, 4, NIL, 0},
  {4, -4, -4, 4, 4, 4}, {-4, -4, -4, 4, 4, 4}, {-4, -4, 4, -4, 4, 4}, {-4, -4, 4, -4, -4, 4}};   // 缺左上、缺右上、缺左下、缺右下
constexpr int FLIP[KINDS] = {0, 2, 1, 3, 4, 5, 7, 6, 9, 8, 11, 10}, TURN[KINDS] = {0, 1, 2, 3, 5, 4, 7, 6, 11, 10, 9, 8}, TIP[KINDS] = {0, 2, 1, 3, 5, 4, 6, 7, 10, 11, 8, 9};

// 对“塔在哪”的一种假设。右边两个单元在左边两个的镜像或者转半圈的位置上，形状可以跟着翻，也可以不翻。整个转了九十度的关卡，是上面两个和下面两个对称
struct Tower {
  static constexpr int LOW = 3, HIGH = 7;   // 上面的大片有几层
  struct Unit { int x, y, shape; };         // “一张”的位置和形状
  std::array<Unit, 2> left{};
  int kind = 0, drop = 0;                   // 右边两个单元：0 左右翻，1 转半圈，2 位置左右翻但形状不翻，3 上下翻（这时它们在下面，不在右边）；再往下挪 drop
  int wide = 4, early = 0;                  // 大片有几层；塔的哪一半早一层开始：0 一起，1 左，2 右，3 上，4 下
  int single = 0, tail = 0;                 // single：1 = 塔的最上面一层是“一张”；tail：塔比 19 层多几层（-1、0、1）
  std::array<int8_t, 8> way{};              // 每层大片和下一层怎么错开，见 Grid::cover。由 judge 挑最说得通的
  double fit = -1e30, tall = 0;             // 有多说得通；其中 12 摞和见过的牌对不对得上的那部分
  // 由上面几项算出来的：“两张”“一张”各在哪；大片以下第一层的样子；早一层开始的那一半的第一层
  std::array<Place, 12> two{}; std::array<Place, 4> one{}; Grid head, first;   // two：每个单元三格，没有的那一格 x = NIL

  std::array<int*, 12> dials() { return {&left[0].x, &left[0].y, &left[0].shape, &left[1].x, &left[1].y, &left[1].shape, &kind, &drop, &wide, &early, &single, &tail}; }
  bool sooner(size_t unit) const {          // 第几个单元（0、1 在左，2、3 在右）早一层开始
    if (early > 2) return int(kind == 1 && unit >= 2 ? !(unit & 1) : unit & 1) == early - 3;
    return early && int(unit >= 2) == early - 1;
  }
  int start(size_t unit) const { return wide - sooner(unit); }  // 这个单元上面有几层大片
  // 第几个单元摆在哪、什么形状
  Unit at(size_t u) const {
    const Unit& q = left[u & 1]; if (u < 2) return q;
    const int turn = left[0].y + left[1].y;
    return {kind == 3 ? q.x : 56 - q.x, (kind == 1 || kind == 3 ? turn - q.y : q.y) + drop, kind == 0 ? FLIP[q.shape] : kind == 1 ? TURN[q.shape] : kind == 3 ? TIP[q.shape] : q.shape};
  }
};

// 没有大片的关卡：从最上面一张起就是塔，隔一层一张直到底。牌分成一块一块（Site::split），块里面各在第几层是确定的，
// 可是每一块的顶离地有几层看不出来，只能假设：tall = 有几层；low = 下面不再有牌了的矮堆
struct Stacks {
  static constexpr int MOST = 64, RISE = 28; int base = 0; std::array<int, MOST> more{}, tall{}; std::array<char, MOST> low{};   // 不矮的都有 base + more 层
  double gain = 0; int total = 0, cut = 0;   // 图案有多支持它；总共几张；几摞没到底就断了
};

struct Layers { std::vector<int> lev, comp, size; };  // 每张牌在第几层（1 = 最上面）、属于哪一堆、每堆几张

// even：这一关左右对称（中线 x = 28）
inline Layers layers(const std::vector<Pos>& p, bool even = false) {
  const int n = int(p.size()); Layers r; r.lev.assign(size_t(n), 1); r.comp.resize(size_t(n)); r.size.assign(size_t(n), 0);
  std::vector<int> order(static_cast<size_t>(n)); for (int i = 0; i < n; i++) order[size_t(i)] = i;
  std::vector<int> root(order); std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a].z > p[b].z; });
  auto find = [&](int i) { while (root[i] != i) i = root[i] = root[root[i]]; return i; };
  std::vector<std::vector<int>> up(n), down(n), side(n);
  for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) if (p[i].z > p[j].z && Board::overlap(p[i], p[j])) { up[j].push_back(i); down[i].push_back(j); root[find(i)] = find(j); }
  for (int j : order) for (int i : up[j]) r.lev[j] = std::max(r.lev[j], r.lev[i] + 1);
  // 上面算出的是“至少第几层”。下面有牌的，正好比它们高一层；下面看不见牌的，多半和同一套格子里紧挨着的牌同层
  auto beside = [&](int i, int j) { int dx = std::abs(p[i].x - p[j].x), dy = std::abs(p[i].y - p[j].y); return (dx == TILE && !dy) || (dy == TILE && !dx); };
  for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) if (up[i].empty() && up[j].empty() && beside(i, j)) root[find(i)] = find(j);
  // 大片边上的牌常常和别的牌连不上，断成一小块。左右都紧挨着大块里差不多同一层的牌，或者一横一竖都挨着，才算大块的。
  // 只挨着一边，或者夹在上下两块中间的，多半是两侧的小堆。左右对称的关卡还可以看对面：同样的位置大半是大块的，这边也是
  struct Touch { int from, to, way, lev; };
  for (bool again = true; again;) {
    again = false; std::vector<int> size(size_t(n), 0); for (int i = 0; i < n; i++) size[find(i)]++;
    std::vector<Touch> touch; for (int i = 0; i < n; i++) if (size[find(i)] < BLOCK) for (int j = 0; j < n; j++) if (size[find(j)] >= BLOCK && beside(i, j)) touch.push_back({find(i), find(j), p[j].x < p[i].x ? 0 : p[j].x > p[i].x ? 1 : p[j].y < p[i].y ? 2 : 3, r.lev[j]});
    for (auto& a : touch) for (auto& b : touch) if (a.from == b.from && a.way < 2 && a.way != b.way && std::abs(a.lev - b.lev) < 2 && find(a.from) != find(a.to)) root[find(a.from)] = find(a.to), again = true;
    if (even) for (auto& a : touch) if (find(a.from) != find(a.to)) {
      int twin = 0, all = 0; for (int i = 0; i < n; i++) if (find(i) == a.from) { all++; for (int j = 0; j < n; j++) if (p[j].x == 56 - p[i].x && p[j].y == p[i].y && find(j) == find(a.to)) { twin++; break; } }
      if (2 * twin > all) root[find(a.from)] = find(a.to), again = true;
    }
  }
  for (int i = 0; i < n; i++) if (down[i].empty()) for (int j = 0; j < n; j++) if (beside(i, j) && find(i) == find(j)) side[i].push_back(j);
  bool moved = true;
  for (int pass = 0; moved && pass < 60; pass++) {
    moved = false;
    for (int k = n - 1; k >= 0; k--) {
      const int i = order[k]; int want = r.lev[i];
      if (!down[i].empty()) { int low = 1 << 20; for (int j : down[i]) low = std::min(low, r.lev[j]); want = std::max(want, low - 1); }
      else {  // 隔一层还有同一套格子，所以左右上下每个方向只看不比它高的牌里最近的一层
        int next[4]; std::fill(next, next + 4, 1 << 20);
        for (int j : side[i]) if (r.lev[j] >= r.lev[i]) { int& q = next[p[j].x < p[i].x ? 0 : p[j].x > p[i].x ? 1 : p[j].y < p[i].y ? 2 : 3]; q = std::min(q, r.lev[j]); }
        for (int q : next) if (q < 1 << 20) want = std::max(want, q);
      }
      if (want > r.lev[i]) { r.lev[i] = want; moved = true; }
      for (int j : down[i]) if (r.lev[j] <= r.lev[i]) r.lev[j] = r.lev[i] + 1, moved = true;
    }
  }
  for (int i = 0; i < n; i++) r.size[r.comp[i] = find(i)]++;
  return r;
}

// 把看得见的和已经拿走的牌整理成已知信息，各种猜法共用
struct Site {
  static constexpr int EDGE = 16, W = 96, H = 112;    // 只看牌堆附近，四周各留两张牌宽
  View v; int known, used = 0;                        // known：眼前的牌有几张；used：已经不在牌堆里的有几张
  std::vector<Pos> all; Layers L;                     // 眼前的在前，拿走的在后
  std::array<int, MAXT> seen{};                       // 不在牌堆里的牌，按图案计数
  static constexpr double TYPICAL = 276, SIGMA = 30;   // 原有的关卡总数先验，见过的 8 份牌位是 219～321 张
  double usual = TYPICAL, spread = SIGMA;              // 从图案反推出来以后（见 deal.hpp 的 tally）就用那个数
  int many(Rng& r) const { return int(std::lround(usual + spread * std::sqrt(-2 * std::log(1 - r.real())) * std::cos(6.283185307 * r.real()))); }
  int least = 0;                                      // 总张数的下限：各种图案的组数差不多一样多，见过 c 组的有 m 种，别的至少也各有 c-1 组
  int distinct = 0, upper = 0, peak = 0;
  bool unequal = false;
  bool neutral = false;
  double upperMean = 0;  // 见到的图案明显分为两批时，上面那批每种平均至少有几组
  std::vector<char> thin, core;                       // 每一堆：是不是盲堆（上下只错开 1 个单位）；是不是主堆的一块
  std::vector<int> tall; int tallest = 0;             // 每一堆有几层；盲堆以外最高的有几层
  std::vector<int> roof; std::vector<char> mist, wall; // 每个格子：最上面的牌在第几层；是不是露着一张认不出的牌；是不是两侧小堆或盲堆的地方
  int top = 1 << 20, end = -(1 << 20), deep = 0;      // 主堆的上下边、最深看到第几层
  int wideMin = 3, wideMax = 5;                       // 大片有几层
  std::map<std::pair<int, int>, int> reach;           // 主堆的每个位置，最深在第几层见过牌
  // 往下可能还有牌的一摞：最低的一张在哪层；low = 两侧小堆。block 和 lids 见 Stacks：在哪一块；最低的一张已经拿走了的话，现在盖着那里的牌（第几个四分之一、在哪一块、在块里第几层）
  struct Column { int x, y, lev; double score; bool low; int block = -1; bool taken = false; std::vector<std::array<int, 3>> lids{}; };
  std::vector<Column> cols;
  bool plain = false;                                 // 没有大片，见 Stacks
  struct Block { int top = 1 << 20, deep = 0, n = 0, again = 0; double x = 0, y = 0; };   // 最上面在第几层、见过几层、几张，其中几张隔一层又出现；中心离中线多远、在多高的地方
  struct Over { int a, b, gap; };                      // a 块压着 b 块：a 的层数至少比 b 多 gap
  std::vector<int> block; std::vector<Block> blocks; std::vector<Over> overs;   // block：每张牌在哪一块，盲堆 = -1
  void split();
  bool regular() const;
  int depth(int i) const { return L.lev[size_t(i)] - blocks[size_t(block[size_t(i)])].top + 1; }   // 在它那一块里是第几层
  // 一个画面内，若每块实际高度、矮堆标志相同，按图案算出来的分就相同。
  // 地形、图案变化即失效，因此只在本轮 ponder 里复用。
  struct Scores {
    std::mutex lock;
    using Key = std::pair<std::array<int, Stacks::MOST>, std::array<char, Stacks::MOST>>;
    std::map<Key, double> values;
  };
  Stacks imagine(Rng& r, Scores* memo = nullptr) const;
  bool goes(const Stacks& s, const Column& c) const;
  void settle(Stacks& s) const;
  void weigh(Stacks& s, Scores* memo = nullptr) const;
  double odds(const Stacks& s) const;
  void ponder(Stacks& s, Rng& r, Scores* memo = nullptr) const;

  int shiftX = 0, shiftY = 0;                         // center 把坐标挪了多少

  explicit Site(const View& view, bool heaps = false, const Law& law = {});   // heaps：不管像不像，都当作没有大片

  static bool inside(int x, int y) { return x >= -EDGE && x < W - EDGE && y >= -EDGE && y < H - EDGE; }
  static size_t cell(int x, int y) { return size_t((y + EDGE) * W + x + EDGE); }
  bool main(int i) const { return core[L.comp[i]]; }
  // f(格子)：(x, y) 处一张牌的四个四分之一，各取中间一格
  template <class F> static void quarters(int x, int y, F f) { for (int dy : {2, 6}) for (int dx : {2, 6}) f(cell(x + dx, y + dy)); }
  // 第 lev 层的 (x, y) 要是有牌，会不会被眼前的牌挡得看不出来
  bool hides(int x, int y, int lev) const {
    if (x < -8 || y < -8 || x > 64 || y > 80) return false;
    bool ok = true; quarters(x, y, [&](size_t c) { ok = ok && (roof[c] < lev || mist[c]); }); return ok;
  }
  // 主堆的牌会不会藏在这里。两侧小堆和盲堆都在最底下，从不和主堆重叠
  bool buries(int x, int y, int lev) const { bool ok = hides(x, y, lev); if (ok) quarters(x, y, [&](size_t c) { ok = ok && !wall[c]; }); return ok; }
  bool foggy(int x, int y) const { bool any = false; if (inside(x, y) && inside(x + 7, y + 7)) quarters(x, y, [&](size_t c) { any = any || mist[c]; }); return any; }
  void center();

  // ---- 反推塔用的
  static constexpr float ODD = 2.5f, EDGY = 1.8f, NO = -1e6f;  // 见到一张解释不了的牌扣多少分；EDGY：塔开始的那一层常常还夹着几张大片的牌，扣得少些
  bool even = false;                                   // 左右对称
  std::vector<Grid> got, none, open, lost;             // 主堆每层：见过牌的位置、确定没有牌的、看不见所以可能有的、和见过的牌对齐却没有的
  std::vector<Grid> got2, none2, open2, lost2;         // 同上，左右对称时用对面的补过。只用于大片
  std::vector<std::array<Grid, 4>> bald;               // 下一层的哪些位置要是有牌，上面该盖着它的地方几乎全空着（按错开的方式分）
  std::vector<float> stray, unit;                      // 大片以下见过的牌都解释不了的话扣多少；一个单元放在某处，三摞加起来能补回多少
  static size_t slot(int w, int tail, int single, int shape, int x, int y) { return size_t(((((w * 3 + tail + 1) * 2 + single) * KINDS + shape) * Grid::ROWS + (y + 8) / 4) * 32 + (x + 8) / 4); }
  float plot(const Tower& t, size_t unit, int shape, int x, int y) const { return x < 0 || x > 56 || y < -4 || y > 60 ? NO : this->unit[slot(t.start(unit), t.tail, t.single, shape, x, y)]; }
  void survey();
  double shafts(const Tower& t) const;
  double judge(Tower& t) const;
  double grade(Tower& t) const;
  inline static std::atomic<uint64_t> nextView{1};
  uint64_t epoch = nextView.fetch_add(1,std::memory_order_relaxed);
  bool build(Tower& t) const;
  int swing(const Tower& t, Rng& r) const;
  Tower dream(Rng& r) const;
  void accept(Tower& t, Tower& q, Rng& r, double trust) const;
  void resettle(Tower& t, Rng& r, double trust) const;
  template <class F> void settle(Tower& t, Rng& r, double trust, int n, F set) const;
  void nudge(Tower& t, Rng& r, double trust) const;
  std::vector<Tower> infer(Rng& r, int threads, std::vector<Tower>* memory) const;
};

// 实机上坐标的原点是随便定的。关卡左右对称、主堆的牌都对齐 4 个单位的格子，据此挪成：中线 x = 28，最上面 y = 0
inline void Site::center() {
  int cx[4] = {}, cy[4] = {}, lo = 1 << 20, hi = -lo, up = lo;
  for (auto& q : all) if (q.x < FAR) { cx[q.x & 3]++; cy[q.y & 3]++; lo = std::min(lo, q.x); hi = std::max(hi, q.x); up = std::min(up, q.y); }
  if (lo > hi) return;
  int mx = int(std::max_element(cx, cx + 4) - cx), my = int(std::max_element(cy, cy + 4) - cy);
  auto snap = [](double want, int phase) { return int(std::lround((want - phase) / 4)) * 4 + phase; };  // 离 want 最近、除以 4 余 phase 的数
  int dx = snap((56 - lo - hi) / 2.0, -mx), dy = snap(-up, -my);
  shiftX = dx; shiftY = dy; for (auto& q : all) if (q.x < FAR) { q.x += dx; q.y += dy; }
  for (auto& f : v.fog) { f[0] += dx; f[1] += dy; }
}

inline Site::Site(const View& view, bool heaps, const Law& law)
    : v(view), known(int(view.pos.size())), all(view.pos), roof(size_t(W * H), 1 << 20), mist(size_t(W * H), 0), wall(mist) {
  neutral=law.blindMode;
  if (law.groups > 0) usual = 3 * law.groups, spread = 3 * law.slack + 3;
  for (int t = 0; t < MAXT; t++) seen[size_t(t)] = v.cleared[size_t(t)] + v.out[size_t(t)];
  for (int t : v.bar) seen[size_t(t)]++;
  for (int n : seen) used += n;
  std::array<int, MAXT> met = seen;
  for (int t : v.type) if (t != UNKNOWN) met[size_t(t)]++;
  std::sort(met.begin(), met.end(), std::greater<int>());
  const int most = (met[0] + 2) / 3;
  peak = most;
  int groups = 0;
  for (int n : met) if (n) {
    const int c = (n + 2) / 3;
    distinct++;
    least += 3 * (most - 1 + (c == most));
    if (n >= 12 && met[0] - n <= 5) { upper++; groups += c; }
  }
  if (upper >= 4 && upper < distinct && met[upper] * 2 <= met[upper - 1]) upperMean = double(groups) / upper;
  // 先验上每种图案的组数接近。只有这种假定所要求的牌数已经很大、
  // 而且确实见到了足够多张牌，才退回三消给出的硬下界。要在推断塔高前更新。
  const int observed = std::accumulate(met.begin(),met.end(),0);
  if (law.flexible && !v.moves && !v.shuffles && !v.undos && !v.mixed && v.hidden<0 &&
      law.nominal>=12 && distinct>=8 && observed>=90) {
    int minimum=0;
    for (int n:met) minimum+=3*((n+2)/3);
    const int even=least+3*(peak-1)*std::max(0,law.nominal-distinct);
    if (even>TYPICAL+SIGMA && even>minimum+12 && peak>=8) {
      unequal=true;
      least=minimum; usual=std::max(TYPICAL,double(minimum)); spread=SIGMA;
    }
  }
  all.insert(all.end(), v.past.begin(), v.past.end()); center();
  const int m = int(all.size());
  // 左右对不对称：一开始就露在外面的牌（上面没有拿走过别的牌），对面同样的位置当时也该看得见
  std::set<std::pair<int, int>> at; for (auto& q : all) if (q.x < FAR) at.insert({q.x, q.y});
  int first = 0, lone = 0;
  for (int i = 0; i < m; i++) if (all[i].x < FAR && !(i < known && v.pile[i])) {
    bool outer = true; for (int j = known; j < m && outer; j++) outer = !(all[j].z > all[i].z && Board::overlap(all[i], all[j]));
    if (outer) first++, lone += !at.count({56 - all[i].x, all[i].y});
  }
  even = first >= 8 && lone * 8 <= first; L = layers(all, even);
  thin.assign(size_t(m), 0); tall.assign(size_t(m), 0);
  std::vector<int> slim(size_t(m), 0);  // 每一堆里有几张像盲堆的。至少一半才算盲堆，免得数错一张就把整个主堆当成盲堆
  for (int i = 0; i < m; i++) {
    tall[L.comp[i]] = std::max(tall[L.comp[i]], L.lev[i]);
    bool one = all[i].x >= FAR || (i < known && v.pile[i]);
    for (int j = 0; j < m && !one; j++) one = std::abs(all[i].x - all[j].x) + std::abs(all[i].y - all[j].y) == 1;
    slim[L.comp[i]] += one;
  }
  for (int i = 0; i < m; i++) thin[i] = L.comp[i] == i && 2 * slim[i] >= L.size[i];
  for (auto& f : v.fog) for (int y = f[1]; y < f[1] + 4; y++) for (int x = f[0]; x < f[0] + 4; x++) if (inside(x, y)) mist[cell(x, y)] = 1;
  // 除了盲堆，大的都是主堆，小的是两侧的小堆（最多三层、十来张；已经有地方挖到底、见到空地的，再大些也算）。
  // 但开局时主堆可能因为有些暗牌认不出而断成几块，所以主堆占得太少时，把最大的碎块也算进来
  std::vector<int> heap; int total = 0, got = 0; core.assign(size_t(m), 0);
  for (int i = 0; i < m; i++) if (L.comp[i] == i && !thin[i]) { heap.push_back(i); total += L.size[i]; tallest = std::max(tallest, tall[i]); }
  std::stable_sort(heap.begin(), heap.end(), [&](int a, int b) { return L.size[a] > L.size[b]; });
  auto ended = [&](int c) {   // 拿走一张以后，下面什么也没有
    for (int i = known; i < m; i++) if (L.comp[i] == c && all[i].x < FAR) { bool any = foggy(all[i].x, all[i].y); for (int j = 0; j < m && !any; j++) any = all[j].z < all[i].z && Board::overlap(all[i], all[j]); if (!any) return true; }
    return false;
  };
  for (int c : heap) {
    int n = L.size[c]; core[c] = n >= BLOCK && !(n <= 15 && tall[c] <= 3 && tallest >= 5) && !(ended(c) && tall[c] <= 4 && tallest >= 6);
    if ((v.hidden < 0 || v.hidden > 40) && got < MAIN * total) core[c] = 1;
    if (core[c]) got += n;
  }

  for (int i = 0; i < known; i++) for (int y = all[i].y; y < all[i].y + TILE; y++) for (int x = all[i].x; x < all[i].x + TILE; x++)
    if (inside(x, y)) roof[cell(x, y)] = std::min(roof[cell(x, y)], L.lev[i]), wall[cell(x, y)] |= !main(i) && (thin[L.comp[i]] || L.size[L.comp[i]] > 1);   // 不是盲堆又单独一张的，说不准

  if (v.hidden) split(), plain = heaps || regular();
  if (plain) for (int c : heap) core[size_t(c)] = 1;   // 没有大片：哪块是塔、哪块是矮堆，留给 imagine() 去猜

  int lo = 1 << 20, hi = -lo, n = 0; double cy = 0; std::vector<int> count(size_t(m) + 32, 0), left(count);  // 主堆每层见过几张、还剩几张
  for (int i = 0; i < m; i++) if (main(i)) {
    lo = std::min(lo, all[i].x); hi = std::max(hi, all[i].x); top = std::min(top, all[i].y); end = std::max(end, all[i].y); cy += all[i].y; n++;
    count[L.lev[i]]++; left[L.lev[i]] += i < known; deep = std::max(deep, L.lev[i]);
    int& r = reach[{all[i].x, all[i].y}]; r = std::max(r, L.lev[i]);
  }
  double cx = (lo + hi) / 2.0; cy = n ? cy / n : 0;

  // 每个位置最低的一张往下还有没有牌
  for (int i = 0; i < m; i++) {
    int x = all[i].x, y = all[i].y, lev = L.lev[i]; if (thin[L.comp[i]]) continue;
    bool go = true; for (int j = 0; j < m && go; j++) go = !(all[j].x == x && all[j].y == y && L.lev[j] > lev);
    if (!go || (i >= known && (!main(i) || !hides(x, y, lev + 2)))) continue;  // 拿走以后下面还有牌的话早就看见了，除非正好被完全盖住
    bool mid = false;  // 隔一层再有的话，中间一定夹着一张：要么看得见，要么正好被完全盖住
    for (int j = 0; j < known && !mid; j++) mid = L.lev[j] == lev + 1 && Board::overlap(all[j], all[i]);
    for (int dx = -4; dx <= 4 && !mid; dx += 4) for (int dy = -4; dy <= 4 && !mid; dy += 4) mid = (dx || dy) && hides(x + dx, y + dy, lev + 1);
    double dx = std::abs(x - cx), dy = std::abs(y - cy);
    if (mid) cols.push_back({x, y, lev, -std::max(dx, dy) - 0.01 * (dx + dy) - (dx < 2 ? 12 : 0), !main(i)});  // 塔都靠近中间，但不在正中线上
  }

  // 大片有几层：张数多的层都是大片，除非它的位置大多隔一层又出现、或者隔一层在上面出现过（那就是塔）。大片快拿完时就确定了
  int last = 0, above = 0;
  for (int l = 1; l <= std::min<int>(deep, Tower::HIGH); l++) if (count[l] > 9) {
    int again = 0, before = 0; auto same = [&](int i, int lev) { for (int j = 0; j < m; j++) if (main(j) && L.lev[j] == lev && all[j].x == all[i].x && all[j].y == all[i].y) return true; return false; };
    for (int i = 0; i < m; i++) if (main(i) && L.lev[i] == l) again += same(i, l + 2), before += same(i, l - 2);
    if (count[l] > 13 || (again * 10 < count[l] * 6 && (l <= Tower::LOW + 1 || before * 10 < count[l] * 6))) last = l;
  }
  for (int l = 1; l <= last; l++) above += left[l];
  wideMin = std::max(last, 3); wideMax = std::max(wideMin, 5);
  if (above <= 4 && last > 1) wideMin = wideMax = last;
  if (plain) for (auto& c : cols) {
    for (int i = 0; i < m; i++) if (block[size_t(i)] >= 0 && all[size_t(i)].x == c.x && all[size_t(i)].y == c.y && L.lev[size_t(i)] == c.lev) c.block = block[size_t(i)], c.taken = i >= known;
    if (c.taken) for (int q = 0; q < 4; q++) {
      const int x = c.x + (q & 1 ? 6 : 2), y = c.y + (q & 2 ? 6 : 2); if (mist[cell(x, y)]) { c.lids.push_back({q, -1, 0}); continue; }   // 露着一张认不出的牌，也许就是它
      for (int i = 0; i < known; i++) if (const Pos& p = all[size_t(i)]; block[size_t(i)] >= 0 && x >= p.x && x < p.x + TILE && y >= p.y && y < p.y + TILE) c.lids.push_back({q, block[size_t(i)], depth(i)});
    }
  }
  if (v.hidden && !plain) survey();
}

// 把盲堆以外的牌分成一块一块，块里面各在第几层是确定的。上下压着的两张多半是一块的，除非中间可能还藏着好几层：
// 上面那张再往上一层的牌，隔一层该又有一张，那一张正好被挡得看不见，而露出来的这张隔一层的上面又没有同样的。左右对称的算一块
inline void Site::split() {
  const int m = int(all.size()); std::map<std::array<int, 3>, int> at; std::map<int, std::vector<int>> level; std::vector<int> root(static_cast<size_t>(m));
  for (int i = 0; i < m; i++) if (root[size_t(i)] = i; !thin[size_t(L.comp[size_t(i)])]) at[{all[size_t(i)].x, all[size_t(i)].y, L.lev[size_t(i)]}] = i, level[L.lev[size_t(i)]].push_back(i);
  auto find = [&](int i) { while (root[size_t(i)] != i) i = root[size_t(i)] = root[size_t(root[size_t(i)])]; return i; };
  auto on = [&](int i, int j) { return all[size_t(i)].z > all[size_t(j)].z && Board::overlap(all[size_t(i)], all[size_t(j)]); };
  for (auto& [lev, down] : level) if (level.count(lev - 1)) for (int j : down) for (int i : level[lev - 1]) if (on(i, j) && find(i) != find(j)) {
    bool gap = false; if (level.count(lev - 2) && !at.count({all[size_t(j)].x, all[size_t(j)].y, lev - 2})) for (int u : level[lev - 2]) if (const Pos& p = all[size_t(u)]; on(u, i)) gap |= !at.count({p.x, p.y, lev}) && hides(p.x, p.y, lev);
    if (!gap) root[size_t(find(i))] = find(j);
  }
  for (auto& [key, i] : at) if (auto it = at.find({56 - key[0], key[1], key[2]}); it != at.end()) root[size_t(find(i))] = find(it->second);
  std::map<int, int> name; block.assign(size_t(m), -1);
  for (auto& [key, i] : at) {
    const int b = block[size_t(i)] = std::min(name.try_emplace(find(i), int(name.size())).first->second, Stacks::MOST - 1); if (b >= int(blocks.size())) blocks.resize(size_t(b) + 1);
    Block& q = blocks[size_t(b)]; q.top = std::min(q.top, key[2]); q.deep = std::max(q.deep, key[2]); q.n++; q.x += std::abs(key[0] - 28); q.y += key[1];
  }
  for (auto& q : blocks) q.x /= q.n, q.y /= q.n, q.deep -= q.top - 1;
  for (auto& [key, i] : at) blocks[size_t(block[size_t(i)])].again += depth(i) >= 3 && at.count({key[0], key[1], key[2] - 2});
  std::map<std::pair<int, int>, int> gap;
  for (auto& [p, i] : at) for (auto& [q, j] : at) if (const int a = block[size_t(i)], b = block[size_t(j)]; a != b && on(i, j)) { int& g = gap.try_emplace({a, b}, -1000).first->second; g = std::max(g, depth(i) - depth(j) + 1); }
  for (auto& [p, g] : gap) overs.push_back({p.first, p.second, g});
}

// 是不是没有大片。只看见过 4 层以上的块：拿走一张以后，隔一层还有没有同样的一张。塔几乎总有，大片多半没有。
// 见过的 8 份真实牌位里 7 份有大片，这个比例一直不到 65%（快打完时 72%）；没有大片的那份，拿走十来张以后就一直在 90% 以上
inline bool Site::regular() const {
  std::set<std::array<int, 3>> at; for (size_t i = 0; i < all.size(); i++) if (block[i] >= 0) at.insert({all[i].x, all[i].y, L.lev[i]});
  int go = 0, stop = 0;
  for (int i = 0; i < int(all.size()); i++) if (const int b = block[size_t(i)]; b >= 0 && blocks[size_t(b)].deep >= 4) {
    const Pos& q = all[size_t(i)]; const int lev = L.lev[size_t(i)] + 2; if (at.count({q.x, q.y, lev})) go++; else if (i >= known && !hides(q.x, q.y, lev)) stop++;
  }
  return go + stop >= 6 && go >= 4 * stop;
}

// 照这种高矮，这一摞往下还有没有牌：最低的一张已经拿走了，下一张却没露出来，那就得正好被更高的牌完全盖住，不然就是到底了
inline bool Site::goes(const Stacks& s, const Column& c) const {
  if (c.block < 0 || s.low[size_t(c.block)]) return false;
  if (!c.taken) return true;
  int hid = 0; const int next = s.tall[size_t(c.block)] - (c.lev - blocks[size_t(c.block)].top) - 2;   // 下一张在从下往上第几层
  for (auto& [q, b, d] : c.lids) if (b < 0 || s.tall[size_t(b)] - d + 1 > next) hid |= 1 << q;
  return hid == 15;
}

// 照 base、more、low 算出每一块有几层、总共几张：压着别人的总要更高
inline void Site::settle(Stacks& s) const {
  for (size_t b = 0; b < blocks.size(); b++) s.tall[b] = s.low[b] ? blocks[b].deep : std::max(blocks[b].deep, s.base + s.more[b]);
  for (bool go = true, once = true; go || once; once = false) { go = false; for (auto& o : overs) if (int& t = s.tall[size_t(o.a)]; t < s.tall[size_t(o.b)] + o.gap && t < 250) t = s.tall[size_t(o.b)] + o.gap, go = true; }
  s.total = used; for (int i = 0; i < known; i++) s.total += 1 + std::max(0, v.pile[size_t(i)]);
  s.cut = 0; for (auto& c : cols) if (const int rest = c.block < 0 ? 0 : (s.tall[size_t(c.block)] - (c.lev - blocks[size_t(c.block)].top + 1)) / 2; rest > 0) { if (goes(s, c)) s.total += rest; else s.cut += !s.low[size_t(c.block)]; }
}

// 随便想一种高矮。靠外的块多半是矮堆；其余的三次里一次一样高、一次有一块（多半靠中间）高出一大截、一次各有各的高度
inline Stacks Site::imagine(Rng& r, Scores* memo) const {
  Stacks s; const int n = int(blocks.size()), way = r.below(3); std::vector<double> w(static_cast<size_t>(n), 0.); double sum = 0;
  for (int b = 0; b < n; b++) { const Block& q = blocks[size_t(b)]; s.low[size_t(b)] = q.again < 2 && r.real() < (q.x >= 14 ? 0.85 : 0.1); if (!s.low[size_t(b)]) sum += w[size_t(b)] = std::exp(-std::abs(q.y - 28) / 12); }
  if (way == 2) for (int b = 0; b < n; b++) s.more[size_t(b)] = r.below(2) ? 1 + r.below(Stacks::RISE) : 0;
  if (way == 1 && sum > 0) { double z = r.real() * sum; int b = 0; while (b < n - 1 && (z -= w[size_t(b)]) > 0) b++; s.more[size_t(b)] = 1 + r.below(Stacks::RISE); }
  const int want = std::max(least, many(r));
  for (settle(s); s.base < 60 && s.total < want; settle(s)) s.base++;
  for (Stacks t = s; s.total < want && t.base > 1; s = t) { t.base--; settle(t); if (t.total < s.total) break; }   // 看不见的地方都放满了，再高也凑不够：用一样多的里面最矮的那种
  weigh(s, memo); return s;
}

// 一种高矮有多说得通：总张数多半在 usual 上下、不会比下限少；塔很少没到底就断；哪一块和别的不一样高，要有像样的理由；图案越整齐越好
// （图案要是本来就乱，gain 都是负的，等于不看）
inline double Site::odds(const Stacks& s) const {
  const double z = (s.total - usual) / spread; double sum = -z * z / 2 - std::max(0, least - s.total) - 2 * s.cut + (s.gain > 30 ? s.gain : std::log1p(std::exp(s.gain)));
  for (size_t b = 0; b < blocks.size(); b++) { const double p = blocks[b].x >= 14 ? 0.85 : 0.1; sum += s.low[b] ? std::log(p) : std::log(1 - p) - (s.more[b] ? std::log(double(Stacks::RISE)) : 0); }
  return sum;
}

// 改几步，每一步改高矮或者改哪块是矮堆，越改越说得通（Metropolis）
inline void Site::ponder(Stacks& s, Rng& r, Scores* memo) const {
  for (int step = 0; step < 16; step++) {
    Stacks t = s; const size_t b = size_t(r.below(int(blocks.size()))); const int way = r.below(4), by = (r.below(2) ? 1 : -1) * (1 + r.below(3)); double fair = 0;
    if (way == 0) t.base += by; else if (way == 1 && blocks[b].again < 2) t.low[b] = !t.low[b]; else if (way == 2 && t.more[b]) t.more[b] += by;
    else fair = (t.more[b] ? -1 : 1) * std::log(double(Stacks::RISE)), t.more[b] = t.more[b] ? 0 : 1 + r.below(Stacks::RISE);   // 从“一样高”跳到某个高度，有 RISE 种跳法，跳回来只有一种
    if (t.base < 1 || t.base > 60 || t.more[b] < 0 || t.more[b] > Stacks::RISE || (way == 2 && s.more[b] && !t.more[b])) continue;
    settle(t); weigh(t, memo); if (std::log(1 - r.real()) < odds(t) - odds(s) + fair) s = t;
  }
}

// 用图案掂量一种高矮：高矮想错了，图案就显得乱（见 deal.hpp）。两种发牌规律都量，取说得通的那种
inline void Site::weigh(Stacks& s, Scores* memo) const {
  s.gain = 0; if (v.mixed || v.pastType.size() != v.past.size()) return;
  if (memo) {
    std::lock_guard<std::mutex> guard(memo->lock);
    const auto it = memo->values.find({s.tall, s.low});
    if (it != memo->values.end()) { s.gain = it->second; return; }
  }
  Dealer::Seen seen; std::vector<int> size; std::map<int, int> foot;   // size：每一层有几张；foot：每个盲堆最下面在第几层
  auto count = [&](int h) { h = std::clamp(h, 1, 250); if (h >= int(size.size())) size.resize(size_t(h) + 1); size[size_t(h)]++; };
  for (int i = 0; i < int(all.size()); i++) if (block[size_t(i)] < 0) { int& f = foot[L.comp[size_t(i)]]; f = std::max(f, L.lev[size_t(i)] + (i < known ? std::max(0, v.pile[size_t(i)]) : 0)); }
  for (int i = 0; i < int(all.size()); i++) if (all[size_t(i)].x < FAR) {
    const int t = i < known ? v.type[size_t(i)] : v.pastType[size_t(i - known)], b = block[size_t(i)], h = 1 + (b < 0 ? foot[L.comp[size_t(i)]] - L.lev[size_t(i)] : s.tall[size_t(b)] - depth(i));
    count(h); if (t >= 0 && t < MAXT) seen.add(h, t);
    if (i < known) for (int k = 1; k <= v.pile[size_t(i)]; k++) count(h - k);
  }
  for (auto& c : cols) if (goes(s, c)) for (int h = s.tall[size_t(c.block)] - (c.lev - blocks[size_t(c.block)].top) - 2; h > 0; h -= 2) count(h);
  if (seen.kind.size() < 12) return;
  seen.sort(); Rng r(all.size()); const int T = 1 + *std::max_element(seen.kind.begin(), seen.kind.end());
  s.gain=0.65*double(seen.chaos(6,r))-double(seen.cost());
  if (!neutral) s.gain=std::max(s.gain,double(seen.real(size,T)));
  if (memo) { std::lock_guard<std::mutex> guard(memo->lock); memo->values.emplace(Scores::Key{s.tall, s.low}, s.gain); }
}

// 把主堆每层有牌、没牌、看不见的位置画成位图，再算好“一个单元放在某处有多说得通”，推塔时直接查
inline void Site::survey() {
  const int levels = std::max(deep + 1, Tower::HIGH + 1); got.resize(size_t(levels) + 1); none = open = lost = got;
  for (size_t i = 0; i < all.size(); i++) if (main(int(i)) && L.lev[i] <= levels && Grid::on(all[i].x, all[i].y)) got[size_t(L.lev[i])].set(all[i].x, all[i].y);
  for (int l = 1; l <= levels; l++) {
    auto &g = got[size_t(l)], &no = none[size_t(l)], &op = open[size_t(l)]; const Grid near = g.around();
    for (int y = -8; y <= 80; y += 4) for (int x = -8; x <= 64; x += 4) if (!g.get(x, y) && !near.get(x, y)) (buries(x, y, l) ? op : no).set(x, y);
    bool lined[2][2] = {}; g.each([&](int x, int y) { lined[(y >> 2) & 1][(x >> 2) & 1] = true; });
    no.each([&](int x, int y) { if (lined[(y >> 2) & 1][(x >> 2) & 1]) lost[size_t(l)].set(x, y); });
  }
  got2 = got; none2 = none; open2 = open; lost2 = lost;
  if (even) for (size_t l = 1; l <= size_t(levels); l++) {   // 这边见过的，对面看不见的地方也该有；这边确定没有的，对面也没有
    got2[l] = got[l] | ((got[l].flip() & open[l]) - got[l].around()); const Grid mine = got2[l] | got2[l].around();
    none2[l] = none[l] | (none[l].flip() - mine); lost2[l] = lost[l] | (lost[l].flip() - mine); open2[l] = open[l] - none2[l] - mine;
  }
  bald.resize(none2.size()); for (size_t l = 1; l < none2.size(); l++) for (int way = 0; way < 4; way++) bald[l][size_t(way)] = none2[l].most(way);

  // 塔的一摞从第 w+1 或 w+2 层开始，隔一层一张，到底为止：见过的加分，确定没有的扣分
  std::array<std::array<std::array<float, 32>, Grid::ROWS>, 2> worth; stray.assign(Tower::HIGH + 1, 0); unit.assign(slot(Tower::HIGH + 1, -1, 0, 0, -8, -8), NO);
  for (int w = Tower::LOW - 1; w <= Tower::HIGH; w++) {
    for (int l = w + 1; l <= levels; l++) stray[size_t(w)] -= (l == w + 1 ? EDGY : ODD) * got[size_t(l)].count();
    for (int tail = -1; tail <= 1; tail++) {
      for (int odd = 0; odd < 2; odd++) for (size_t k = 0; k < Grid::ROWS; k++) for (size_t c = 0; c < 32; c++) {
        float sum = 0;
        for (int l = w + 1 + odd; l <= w + TOWER + tail; l += 2) {
          if (l <= levels && got[size_t(l)].r[k] >> c & 1) sum += l == w + 1 ? EDGY : ODD; else if (none[size_t(std::min(l, levels))].r[k] >> c & 1) sum -= 4;
        }
        worth[size_t(odd)][k][c] = std::max(sum, -12.f);
      }
      auto at = [&](int odd, int x, int y) { return worth[size_t(odd)][size_t((y + 8) / 4)][size_t((x + 8) / 4)]; };
      for (int one = 0; one < 2; one++) for (int s = 0; s < KINDS; s++) for (int y = -4; y <= 60; y += 4) for (int x = 0; x <= 56; x += 4) {
        const int* q = SHAPE[s]; float sum = at(!one, x, y); bool fits = true;
        for (int k = 0; k < 6 && q[k] != NIL && fits; k += 2) { const int x1 = x + q[k], y1 = y + q[k + 1]; fits = x1 >= 0 && x1 <= 56 && y1 >= -4 && y1 <= 60; if (fits) sum += at(one, x1, y1); }
        if (fits) unit[slot(w, tail, one, s, x, y)] = sum;
      }
    }
  }
}

// 四个单元加起来有多说得通
inline double Site::shafts(const Tower& t) const {
  double sum = stray[size_t(t.wide)];
  for (size_t u = 0; u < 4; u++) { const auto q = t.at(u); sum += double(plot(t, u, q.shape, q.x, q.y)); }
  return sum;
}

// 由几个参数摆出整座塔；摆不下（同一层里互相重叠，或者出界）就返回 false
inline bool Site::build(Tower& t) const {
  Grid a, b;
  for (size_t u = 0; u < 4; u++) {
    const auto q = t.at(u); const int* s = SHAPE[q.shape]; t.one[u] = {q.x, q.y};
    for (size_t k = 0; k < 3; k++) t.two[3 * u + k] = s[2 * k] == NIL ? Place{NIL, 0} : Place{q.x + s[2 * k], q.y + s[2 * k + 1]};
  }
  for (auto& p : t.one) { if (p.x < 0 || p.x > 56 || p.y < -4 || p.y > 60) return false; b.set(p.x, p.y); }
  for (auto& p : t.two) if (p.x != NIL) { if (p.x < 0 || p.x > 56 || p.y < -4 || p.y > 60) return false; a.set(p.x, p.y); }
  if ((a & a.around()).count() || (b & b.around()).count() || b.count() < 4 || a.count() < 7) return false;
  t.head = t.single ? b : a; t.first = Grid{};
  if (t.early) { Grid late; for (size_t u = 0; u < 4; u++) { Grid& to = t.sooner(u) ? t.first : late; if (t.single) to.set(t.one[u].x, t.one[u].y); else for (size_t k = 3 * u; k < 3 * u + 3; k++) if (t.two[k].x != NIL) to.set(t.two[k].x, t.two[k].y); } t.head = late; }
  return true;
}

// 大片都是一块一块的：一个位置有没有牌，多半和旁边隔一张牌宽的位置一样。
// 旁边有牌的比空着的多 d 个时，这里有牌的可能性是 1 / (1 + exp(-(LEAN + BOND * d)))，两个数由真实牌位统计而来
constexpr double LEAN = 0.2, BOND = 1.45;

// 一层里 has 这些位置有牌、bare 这些位置空着，这种样子有多常见（对数）：每个位置只看左边和上边。half：只算这几列
inline double blocky(const Grid& has, const Grid& bare, uint32_t half) {
  static const auto odds = [] { std::array<std::array<double, 2>, 5> o; for (int d = 0; d < 5; d++) { const double z = LEAN + BOND * (d - 2); o[size_t(d)] = {-std::log1p(std::exp(-z)), -std::log1p(std::exp(z))}; } return o; }();
  std::array<std::array<int, 2>, 5> n{};
  uint32_t H[Grid::ROWS + 2] = {}, B[Grid::ROWS + 2] = {}; std::memcpy(H + 2, has.r.data(), sizeof has.r); std::memcpy(B + 2, bare.r.data(), sizeof bare.r);
#if SHEEP_GRID_NEON
  const uint32x4_t side = vdupq_n_u32(half); uint8x16_t c[5][2]; for (auto& q : c) q[0] = q[1] = vdupq_n_u8(0);
  for (size_t k = 0; k < Grid::ROWS; k += 4) {
    const uint32x4_t h = vld1q_u32(H + 2 + k), e = vld1q_u32(B + 2 + k), left = vshlq_n_u32(h, 2), up = vld1q_u32(H + k), noLeft = vshlq_n_u32(e, 2), noUp = vld1q_u32(B + k);
    const uint32x4_t all = vandq_u32(left, up), none = vandq_u32(noLeft, noUp), some = vorrq_u32(left, up), no = vorrq_u32(noLeft, noUp), more = vbicq_u32(vbicq_u32(some, all), no), less = vbicq_u32(vbicq_u32(no, none), some);
    const uint32x4_t by[5] = {none, less, vmvnq_u32(vorrq_u32(vorrq_u32(none, less), vorrq_u32(more, all))), more, all}, hh = vandq_u32(h, side), ee = vandq_u32(e, side);
    for (size_t d = 0; d < 5; d++) c[d][0] = vaddq_u8(c[d][0], vcntq_u8(vreinterpretq_u8_u32(vandq_u32(hh, by[d])))), c[d][1] = vaddq_u8(c[d][1], vcntq_u8(vreinterpretq_u8_u32(vandq_u32(ee, by[d]))));
  }
  for (size_t d = 0; d < 5; d++) n[d] = {int(vaddlvq_u8(c[d][0])), int(vaddlvq_u8(c[d][1]))};
#else
  for (size_t k = 0; k < Grid::ROWS; ++k) {
    const uint32_t h=H[k+2], e=B[k+2], left=h<<2, up=H[k], noLeft=e<<2, noUp=B[k];
    const uint32_t all=left & up, none=noLeft & noUp, some=left | up, no=noLeft | noUp;
    const uint32_t more=some & ~all & ~no, less=no & ~none & ~some;
    const uint32_t by[5]={none,less,~(none|less|more|all),more,all};
    for (size_t d=0;d<5;++d) {
      n[d][0] += std::popcount(h & half & by[d]);
      n[d][1] += std::popcount(e & half & by[d]);
    }
  }
#endif
  double sum = 0; for (size_t d = 0; d < 5; d++) sum += n[d][0] * odds[d][0] + n[d][1] * odds[d][1];
  return sum;
}

// 这种假设有多说得通（对数）：从塔顶开始一层层往上扩，看眼前的牌在不在扩出来的范围里、范围里露着的地方又缺了几张
inline double Site::judge(Tower& t) const {
  // 同一帧里重采样后会反复遇到完全相同的塔。输入还包括逐层错开的猜测。
  // 每个线程独立缓存，完整比对输入，任何碰撞只会重算。换帧必换序号。
  struct Entry {
    uint64_t frame;
    std::array<int,12> dials;
    std::array<int8_t,8> before, after;
    double fit, tall;
  };
  static thread_local Entry cache[512]{};
  std::array<int,12> key;
  uint64_t h = 0; size_t i=0;
  for (int* p:t.dials()) { key[i++]=*p; h=h*131+uint32_t(*p); }
  uint64_t pattern; std::memcpy(&pattern,t.way.data(),sizeof pattern);
  h = (h ^ pattern)*0x9e3779b97f4a7c15ull;
  auto& e=cache[h>>55];
  if (epoch==e.frame && key==e.dials && t.way==e.before) {
    t.tall=e.tall; t.way=e.after; return e.fit;
  }
  e.frame=epoch; e.dials=key; e.before=t.way;
  e.fit=grade(t); e.tall=t.tall; e.after=t.way;
  return e.fit;
}

inline double Site::grade(Tower& t) const {
  static const double WAY[4] = {-0.2, -2.6, -2.6, -3.5};
  double sum = 0; bool mixed = false;                                       // mixed：下面有一层是“随便”错开的，几套格子混在一起
  const uint32_t half = even ? 0x3FF : ~0u;                                 // 左右对称的，两边是一回事，只算左边（x 不超过 28）
  Grid up = t.head | (got[size_t(t.wide) + 1] - t.head.around());           // 和塔的第一层同层的，还可能有几张大片的牌
  for (int l = t.wide; l >= 1; l--) {
    Grid g = got2[size_t(l)], bar;                                          // bar：这一层被早开始的那一半塔占住的地方
    const bool last = l == t.wide && t.early; if (last) sum -= double(ODD) * (got[size_t(l)] & t.first).count(), g = g - t.first, bar = t.first | t.first.around();
    double top = -1e30; Grid next; std::array<Grid, 4> cover; up.covers(cover);
    for (int way = 0; way < 4; way++) {
      Grid q = cover[size_t(way)]; if (last) q = q - bar;
      Grid gone = (mixed || way == 3 ? lost2 : none2)[size_t(l)] & q, can = q & open2[size_t(l)]; if (l > 1) { const Grid cut = can & bald[size_t(l) - 1][size_t(t.way[size_t(l) - 1])]; gone = gone | cut; can = can - cut; }
#if SHEEP_GRID_NEON
      int strange = 0; { uint8x16_t c = vdupq_n_u8(0); const uint32x4_t side = vdupq_n_u32(half); for (size_t k = 0; k < Grid::ROWS; k += 4) c = vaddq_u8(c, vcntq_u8(vreinterpretq_u8_u32(vandq_u32(vbicq_u32(vld1q_u32(&g.r[k]), vld1q_u32(&q.r[k])), side)))); strange = int(vaddlvq_u8(c)); }
#else
      int strange = 0;
      for (size_t k=0;k<Grid::ROWS;++k) strange+=std::popcount(g.r[k] & ~q.r[k] & half);
#endif
      const double s = blocky(g & q, gone, half) - double(ODD) * strange + WAY[way];
      if (s > top + 1e-9) top = s, next = can, t.way[size_t(l)] = int8_t(way);
    }
    sum += top; mixed = mixed || t.way[size_t(l)] == 3; up = next | g; if (last) up = up | t.first;
  }
  // 见到牌之前，各种塔本来就有多常见
  static const double SHAPES[KINDS] = {-1.0, -1.4, -1.4, -2.3, -3, -3, -3, -3, -3, -3, -3, -3}, KIND[4] = {-0.8, -1.1, -1.6, -2.0}, WIDE[8] = {0, 0, 0, -1.4, -1.0, -1.3, -2.3, -3};
  static const double ACROSS[4] = {-2.2, -1.0, -0.5, -2.0};                 // 左边两个单元的 x：12、16、20、24
  double middle = 0; for (auto& p : t.one) middle += p.y / 4.0;             // 塔总在大片的正中间一带
  middle = (middle - (top + end) / 2.0) / 4.5; sum -= middle * middle / 2;
  for (auto& u : t.left) sum += SHAPES[u.shape] + (t.kind == 3 ? -2.2 : u.x >= 12 && u.x <= 24 ? ACROSS[(u.x - 12) / 4] : -4);
  if (t.kind == 3) { double across = 0; for (auto& p : t.one) across += p.x / 4.0; across = (across - 28) / 8; sum -= across * across / 2; }
  if (t.kind == 3 ? t.left[0].y != t.left[1].y : t.left[0].x != t.left[1].x) sum -= t.kind == 3 ? 1 : 2;   // 左边两个单元多半上下对齐
  const int a = t.left[0].shape, b = t.left[1].shape; if (a != b && !(a + b == 3 && a * b) && !(a >= 8 && b >= 8)) sum -= 1.5;   // 两个单元的形状多半一样，或者互为翻转
  sum += KIND[t.kind] + WIDE[t.wide]; if (even) sum += t.kind & 1 ? -2.5 : 0.3;
  if (t.kind != 3 && t.drop) sum -= t.kind == 1 ? 1.5 : 3;
  if (t.single) sum -= 7;
  if (t.tail) sum -= t.tail > 0 ? 1.5 : 3;
  if (t.early) sum -= 3;
  { int apart = 0; for (auto& p : t.two) apart += p.x != NIL; if (!t.single && !t.early && t.head.count() < apart) sum -= 2.5; }   // 两个单元共用一摞
  t.tall = shafts(t); return sum + t.tall;
}

inline int Site::swing(const Tower& t, Rng& r) const {   // 右边比左边低多少
  if (t.kind == 3) return ((top + end) - (t.left[0].y + t.left[1].y)) / 4 * 4 + 4 * (r.below(5) - 2);
  if (t.kind != 1 || r.below(3) == 0) return r.below(6) ? 0 : 4 * (r.below(17) - 8);
  return ((top + end) - (t.left[0].y + t.left[1].y)) / 4 * 4 + 4 * (r.below(3) - 1);
}

inline Tower Site::dream(Rng& r) const {  // 凭经验随便想一座塔
  Tower t;
  do {
    t.kind = r.below(8) ? r.below(3) : 3; for (auto& u : t.left) u = {t.kind == 3 ? 12 + 4 * r.below(9) : 12 + 4 * r.below(4), 4 * r.below(13), r.below(5) ? r.below(4) : r.below(KINDS)};
    t.drop = swing(t, r); t.wide = Tower::LOW + r.below(Tower::HIGH - Tower::LOW + 1); t.single = !r.below(8); t.tail = r.below(4) ? 0 : r.below(4) ? 1 : -1; t.early = r.below(6) ? 0 : 1 + r.below(4); for (auto& w : t.way) w = int8_t(r.below(6) ? 0 : 1 + r.below(3));
  } while (!build(t));
  t.fit = judge(t); return t;
}

// 按 exp(key) 的比例抽一个。exp 用连乘近似：太小的当 0
inline int draw(const float* key, int n, Rng& r) {
  static thread_local float w[2048]; float top = -1e30f, all = 0; for (int k = 0; k < n; k++) top = std::max(top, key[k]);
  for (int k = 0; k < n; k++) { float e = std::max(0.f, 1 + (key[k] - top) / 256); e *= e; e *= e; e *= e; e *= e; e *= e; e *= e; e *= e; e *= e; w[k] = e; }
  for (int k = 0; k < n; k++) all += w[k];
  float z = float(r.real()) * all; int k = 0; while (k < n - 1 && (z -= w[k]) > 0) k++;
  return k;
}

// 提出一种新的安排：是照着“塔的 12 摞和见过的牌对不对得上”抽出来的，所以只剩上面的大片说不说得通要看
inline void Site::accept(Tower& t, Tower& q, Rng& r, double trust) const {
  if (!build(q)) return;
  q.fit = judge(q); const double gain = (q.fit - q.tall) - (t.fit - t.tall); if (gain > -1e-9 || r.real() < std::exp(trust * gain)) t = q;
}

// 一个单元重新选地方和形状
inline void Site::resettle(Tower& t, Rng& r, double trust) const {
  static thread_local float key[KINDS * 14 * 10]; const size_t u = size_t(r.below(2)), v = 1 - u; const auto& o = t.left[v]; float* k = key; const float one = float(trust); const bool turned = t.kind & 1; const int wideX = t.kind == 3 ? 10 : 5;
  for (int s = 0; s < KINDS; s++) for (int y = 0; y <= 52; y += 4) {   // 转半圈、上下翻的，一个单元挪了位置，对面两个都跟着变
    const float side = turned ? plot(t, 2 + v, t.kind == 1 ? TURN[o.shape] : TIP[o.shape], t.kind == 1 ? 56 - o.x : o.x, y + t.drop) : 0;
    const int other = t.kind == 1 ? TURN[s] : t.kind == 0 ? FLIP[s] : t.kind == 3 ? TIP[s] : s, far = (turned ? o.y : y) + t.drop;
    // 同一行里挨着的几个 x，在表里也挨着：对面的那个，左右翻的往回走，上下翻的往前走
    static constexpr std::array<float, 10> OUT = {NO, NO, NO, NO, NO, NO, NO, NO, NO, NO};
    const float *mine = &unit[slot(t.start(u), t.tail, t.single, s, 8, y)], *over = far < -4 || far > 60 ? nullptr : &unit[slot(t.start(2 + u), t.tail, t.single, other, t.kind == 3 ? 8 : 48, far)];
    if (t.kind == 3) { const float* p = over ? over : OUT.data(); for (int e = 0; e < wideX; e++) k[e] = one * (mine[e] + p[e] + side); }
    else { const float* p = over ? over : OUT.data() + 9; for (int e = 0; e < wideX; e++) k[e] = one * (mine[e] + p[-e] + side); }
    k += wideX;
  }
  const int e = draw(key, KINDS * 14 * wideX, r); Tower q = t; q.left[u] = {8 + 4 * (e % wideX), 4 * (e / wideX % 14), e / (14 * wideX)};
  if (q.left[u].x == t.left[u].x && q.left[u].y == t.left[u].y && q.left[u].shape == t.left[u].shape) return;
  accept(t, q, r, trust);
}

// 其余几项重新安排：set(q, k) 是第 k 种安排
template <class F> void Site::settle(Tower& t, Rng& r, double trust, int n, F set) const {
  static thread_local float key[128]; Tower q = t; for (int k = 0; k < n; k++) set(q, k), key[k] = float(trust * shafts(q));   // set 每次都把它管的几项全写一遍，不用每次抄一座新的塔
  set(q, draw(key, n, r)); accept(t, q, r, trust);
}

inline void Site::nudge(Tower& t, Rng& r, double trust) const {  // 改一处：更说得通就留下，不如原来的偶尔也留下
  const int k = r.below(11);
  if (k < 4) return resettle(t, r, trust);   // 一个单元放哪儿、什么形状
  if (k < 6) return settle(t, r, trust, 4 * 17, [](Tower& q, int e) { q.kind = e / 17; q.drop = 4 * (q.kind == 3 ? e % 17 : e % 17 - 8); });   // 右边两个单元怎么摆
  if (k < 8) return settle(t, r, trust, (Tower::HIGH - Tower::LOW + 1) * 10, [](Tower& q, int e) { q.wide = Tower::LOW + e / 10; q.single = e % 2; q.early = e / 2 % 5; });   // 从第几层开始
  if (k == 10) return settle(t, r, trust, 3, [](Tower& q, int e) { q.tail = e - 1; });   // 塔有几层
  Tower q = t;
  if (k == 8) { int dx = 4 * (r.below(3) - 1), dy = 4 * (r.below(3) - 1); for (auto& e : q.left) e.x += dx, e.y += dy; if (!r.below(3)) for (auto& e : q.left) e.shape = q.left[0].shape; } else q = dream(r);
  if (!build(q)) return;
  q.fit = judge(q); if (q.fit > t.fit - 1e-9 || r.real() < std::exp((q.fit - t.fit) * trust)) t = q;
}

// 一群假设从“随便想的”慢慢变成“照着眼前的牌推出来的”：越往后越看重说得通的程度，说不通的淘汰，换成说得通的复制品再各自小改。
// 最后剩下的一群就是按可信度抽出来的样本：线索少时五花八门，线索多时基本一致。
// memory 是上一步剩下的一群（坐标和 View 里的一致）：线索是一点点增加的，把它们和重新想的合在一起接着筛，越往后越准
inline std::vector<Tower> Site::infer(Rng& r, int threads, std::vector<Tower>* memory) const {
  constexpr int CROWD = 128, ROUNDS = 14, STEPS = 6;
  // 先拿当前画面核对上一步的推断。只复用仍能摆下的塔，保留一批从零开始的假设，
  // 以免一处新露出的牌把整群困在错误的解里。初次、记忆损坏或明显不符时全量重算。
  std::vector<Tower> prior; int matching = 0;
  if (memory) for (Tower t : *memory) {
    bool fine = t.kind >= 0 && t.kind < 4 && t.wide >= Tower::LOW && t.wide <= Tower::HIGH && t.early >= 0 && t.early < 5 && !(t.drop & 3) && std::abs(t.tail) <= 1 && !(t.single & ~1);
    for (auto& u : t.left) u.x += shiftX, u.y += shiftY, fine = fine && Grid::on(u.x, u.y) && u.shape >= 0 && u.shape < KINDS;
    if (fine && build(t)) {
      t.fit = judge(t);
      matching += t.tall > -20;
      prior.push_back(t);
    }
  }
  const bool warm = matching >= CROWD / 2;
  const int fresh = warm ? 24 : CROWD;
  std::vector<Tower> now(static_cast<size_t>(fresh)); std::vector<double> w;
  std::vector<Rng> dice; for (int i = 0; i < CROWD; i++) dice.emplace_back(r.next());   // 每种假设用自己的随机数：分给几个线程做，结果都一样
  auto polish = [&](double trust) { share(threads, int(now.size()), [&](int i) { for (int s = 0; s < (warm ? 4 : STEPS); s++) nudge(now[size_t(i)], dice[size_t(i)], trust); }); };
  // 按可信度重新抽一遍：to - from 是这次多看重的部分
  auto sift = [&](std::vector<Tower>& crowd, size_t want, double more) {
    std::vector<Tower> next; next.reserve(want); double top = -1e300, sum = 0, run = 0; w.resize(crowd.size()); for (auto& t : crowd) top = std::max(top, t.fit);
    for (size_t i = 0; i < crowd.size(); i++) sum += w[i] = std::exp(more * (crowd[i].fit - top));
    const double at = r.real(); for (size_t i = 0; i < crowd.size(); i++) { run += w[i] / sum * double(want); while (next.size() < want && at + double(next.size()) < run) next.push_back(crowd[i]); }
    while (next.size() < want) next.push_back(crowd.back());
    crowd.swap(next);
  };
  double trust = 0; share(threads, fresh, [&](int i) { Tower& t = now[size_t(i)]; Rng& q = dice[size_t(i)]; t = dream(q); for (int k = 0; k < 5; k++) if (Tower other = dream(q); other.fit > t.fit) t = other; });
  for (int round = 1; round <= ROUNDS; round++) {
    const double to = std::pow(double(round) / ROUNDS, 2.0); sift(now, size_t(fresh), to - trust); trust = to; polish(to);
  }
  if (memory) {
    now.insert(now.end(), prior.begin(), prior.end());
    sift(now, CROWD, 1); polish(1);
    *memory = now; for (auto& t : *memory) for (auto& u : t.left) u.x -= shiftX, u.y -= shiftY;
  }
  return now;
}

// 照着已知信息编出一种完整的牌位。plan：塔在哪；没有的话（主堆认不出来），就从眼前的位置往下接
inline Guess compose(const Site& k, Rng& r, const Tower* plan = nullptr, const Stacks* stacks = nullptr, const Law& law = {}) {
  const View& v = k.v; const int known = k.known; Guess g; Board& b = g.b; State& s = g.s;
  b.pos.assign(k.all.begin(), k.all.begin() + known); s.type = v.type; g.lit = v.lit; g.blind = v.hidden != 0;
  s.bar = v.bar; s.out = v.out; s.moves = v.moves; s.shuffles = v.shuffles; s.undos = v.undos; s.held = v.held; s.mixed = v.mixed; s.used = k.seen;
  std::vector<int> deep = k.L.lev; int floor = 0;   // 每张牌在第几层。没有大片的关卡，照这种猜法把各块的底对齐，floor = 最下面一层
  if (stacks) { for (size_t q = 0; q < k.blocks.size(); q++) floor = std::max(floor, stacks->tall[q]); for (size_t i = 0; i < k.all.size(); i++) if (const int q = k.block[i]; q >= 0) deep[i] = floor - stacks->tall[size_t(q)] + k.depth(int(i)); }
  for (int i = 0; i < known; i++) b.pos[i].z = -deep[size_t(i)];
  constexpr int DEPTH = 64; std::vector<std::vector<Pos>> at(DEPTH);  // 每层已有的牌，含拿走的和编出来的
  for (size_t i = 0; i < k.all.size(); i++) if (!(int(i) < known && v.pile[i]) && deep[i] < DEPTH) at[size_t(deep[i])].push_back(k.all[i]);
  std::vector<int> bare; for (int i = 0; i < known; i++) if (v.lit[size_t(i)] && k.all[size_t(i)].x < FAR) bare.push_back(i);
  auto add = [&](int x, int y, int lev) {
    if (int(b.pos.size()) >= MAXN - 8) return false;
    for (int i : bare) if (deep[size_t(i)] > lev && Board::overlap(k.all[size_t(i)], {x, y, 0})) return false;   // 亮着的牌上面不可能还有牌
    b.pos.push_back({x, y, -lev}); s.type.push_back(UNKNOWN); if (lev > 0 && lev < DEPTH) at[size_t(lev)].push_back({x, y, 0});
    return true;
  };
  auto clash = [&](int x, int y, int lev) { if (lev > 0 && lev < DEPTH) for (auto& q : at[size_t(lev)]) if (Board::overlap(q, {x, y, 0})) return true; return false; };
  for (int i = 0; i < known; i++) for (int n = 1; n <= v.pile[i]; n++) { b.pos.push_back({b.pos[i].x, b.pos[i].y, -deep[size_t(i)] - n}); s.type.push_back(UNKNOWN); }
  const int sure = int(b.pos.size());  // 到这里为止都是确定有的

  // 两侧的小堆：第三层和第一层一样，中间那层夹在第一层的空当里，常常被完全盖住。只有一张、下面又看不见东西的不算
  auto sides = [&](int block = -1) {   // block：没有大片的关卡，只管这一块矮堆
    const int roof = block < 0 ? 0 : k.blocks[size_t(block)].top - 1, down = block < 0 ? 0 : floor - stacks->tall[size_t(block)];   // 它的第一层，在画面上算第 roof + 1 层，在这种猜法里算第 down + 1 层
    std::vector<Pos> tops; std::map<std::pair<int, int>, int> on;   // 小堆第一层的牌；中间那层可能的位置，各被其中几张压着
    for (int i = 0; i < known; i++) if (k.L.lev[i] == roof + 1 && k.all[i].x < FAR && (block < 0 ? !k.main(i) && !k.thin[k.L.comp[i]] : k.block[size_t(i)] == block)) tops.push_back(k.all[i]);
    for (auto& q : tops) for (int dx = -4; dx <= 4; dx += 4) for (int dy = -4; dy <= 4; dy += 4) if ((dx || dy) && k.hides(q.x + dx, q.y + dy, roof + 2)) on[{q.x + dx, q.y + dy}]++;
    std::vector<std::array<int, 3>> gaps; for (auto& [at, n] : on) if (n > 1) gaps.push_back({-n, at.first, at.second});
    std::sort(gaps.begin(), gaps.end());                            // 压着的张数多的先放。下面都有东西了，就不用再放
    for (auto [n, x, y] : gaps) if (!clash(x, y, down + 2) && std::any_of(tops.begin(), tops.end(), [&](const Pos& q) { return Board::overlap(q, {x, y, 0}) && !clash(q.x, q.y, down + 2); })) add(x, y, down + 2);
    for (auto& c : k.cols) if ((block < 0 ? c.low : c.block == block) && c.lev == roof + 1 && clash(c.x, c.y, down + 2) && !clash(c.x, c.y, down + 3)) add(c.x, c.y, down + 3);
  };

  struct Shaft { int x, y, lev, up = 0; }; std::vector<Shaft> tower;  // 塔的每一摞，它目前最低的一张在第几层，以及它早几层开始
  size_t from = 0, to = 0;                                             // 塔的牌是 b.pos 里的哪一段，从上往下一层层放的
  const int wide = plan ? plan->wide : k.wideMin + r.below(k.wideMax - k.wideMin + 1), bottom = std::max(wide + TOWER + (plan ? plan->tail : 0), k.deep);
  if (v.hidden && stacks) {   // 没有大片：每一摞从见过的最低一张往下，隔一层一张
    for (size_t q = 0; q < k.blocks.size(); q++) if (stacks->low[q]) sides(int(q));
    for (auto& c : k.cols) if (k.goes(*stacks, c)) tower.push_back({c.x, c.y, floor - stacks->tall[size_t(c.block)] + c.lev - k.blocks[size_t(c.block)].top + 1});
    from = b.pos.size(); for (int lev = 2; lev <= floor; lev++) for (auto& c : tower) if (c.lev == lev - 2) { if (!clash(c.x, c.y, lev)) add(c.x, c.y, lev); c.lev = lev; }
    to = b.pos.size();
  } else if (v.hidden && plan) {
    // 两侧小堆：对面见过的，这边看不见的地方也该有
    if (k.even) for (size_t i = 0; i < k.all.size(); i++) if (!k.main(int(i)) && !k.thin[size_t(k.L.comp[i])] && k.all[i].x < FAR) {
      const int x = 56 - k.all[i].x, y = k.all[i].y, lev = k.L.lev[i]; if (k.hides(x, y, lev) && !clash(x, y, lev)) add(x, y, lev);
    }
    sides();

    // 大片：从塔顶往上一层层摆。下一层错开半张的位置里，看不见的多半有牌
    const int levels = int(k.got.size()) - 1; bool mixed = false; Grid up = plan->head | (k.got[size_t(wide) + 1] - plan->head.around());
    for (int lev = wide; lev >= 1; lev--) {
      const size_t l = size_t(lev); const int way = plan->way[l]; mixed = mixed || way == 3;
      const Grid first = lev == wide ? plan->first : Grid{}, bar = first | first.around(), q = up.cover(way) - bar;   // first：塔有一半早一层开始，占了这一层的几处
      const Grid seen = k.got[l] - first, twin = k.got2[l] - k.got[l] - bar;                                          // twin：对面有、这边看不见的
      Grid can = q & k.open2[l], bare; if (lev > 1) bare = can & k.bald[l - 1][size_t(plan->way[l - 1])], can = can - bare;
      Grid here = seen | first, near = here.around();
      auto put = [&](int x, int y) { if (near.get(x, y) || here.get(x, y) || !add(x, y, lev)) return; here.set(x, y); near = here.around(); };
      twin.each([&](int x, int y) { if (r.below(30)) put(x, y); });
      std::vector<Place> spots; can.each([&](int x, int y) { if (!near.get(x, y) && !here.get(x, y)) spots.push_back({x, y}); });
      for (size_t i = spots.size(); i > 1; i--) std::swap(spots[i - 1], spots[size_t(r.below(int(i)))]);
      if (mixed && here.count()) std::stable_partition(spots.begin(), spots.end(), [&](const Place& p) {   // 混了几套格子的层，先放和见过的牌对齐的
        bool ok = false; seen.each([&](int x, int y) { ok = ok || (!((x - p.x) % TILE) && !((y - p.y) % TILE)); }); return ok;
      });
      // 看不见的先当作都有牌，再照着旁边的样子改几遍：旁边空着的多，这里就多半也空着
      Grid have = here, gone = ((mixed ? k.lost2 : k.none2)[l] & q) | bare; for (auto& p : spots) have.set(p.x, p.y);
      for (int pass = 0; pass < 3; pass++) for (auto& p : spots) if (!k.foggy(p.x, p.y)) {
        int more = 0; for (auto& d : {Place{-TILE, 0}, Place{TILE, 0}, Place{0, -TILE}, Place{0, TILE}}) if (Grid::on(p.x + d.x, p.y + d.y)) more += have.get(p.x + d.x, p.y + d.y) - gone.get(p.x + d.x, p.y + d.y);
        const bool yes = r.real() < 1 / (1 + std::exp(-(LEAN + BOND * more)));
        auto mark = [&](int x) { (yes ? have : gone).set(x, p.y); (yes ? gone : have).clear(x, p.y); };
        mark(p.x); if (k.even && p.x != 28 && (q & k.open2[l]).get(56 - p.x, p.y)) mark(56 - p.x);   // 左右对称
      }
      for (auto& p : spots) if (have.get(p.x, p.y)) put(p.x, p.y);
      if (lev > 1) (k.got[l - 1] - (here.around() | here)).each([&](int x, int y) {   // 上一层见过的牌，下面总要有东西托着
        std::vector<Place> c; for (int dx : {-4, 4}) for (int dy : {-4, 4}) if (Grid::on(x + dx, y + dy) && k.open[l].get(x + dx, y + dy) && !near.get(x + dx, y + dy)) c.push_back({x + dx, y + dy});
        if (!c.empty()) { const Place p = c[size_t(r.below(int(c.size())))]; put(p.x, p.y); }
      });
      up = here;
    }

    // 塔：每一摞从最上面到底，隔一层一张。见过的不用再放，确定没有的不放
    auto shaft = [&](const Place& p, bool odd, size_t unit) {
      const int from = plan->start(unit) + 1 + odd; int low = from - 2;
      for (int lev = from; lev <= bottom; lev += 2) {
        if (lev <= levels && k.got[size_t(lev)].get(p.x, p.y)) low = lev;
        else if (lev > levels ? !k.none[size_t(levels)].get(p.x, p.y) : k.open[size_t(lev)].get(p.x, p.y)) break;
        else return;
      }
      tower.push_back({p.x, p.y, low, wide - plan->start(unit)});
    };
    std::set<std::pair<int, int>> met;   // 两个单元共用的一摞只放一次
    for (size_t u = 0; u < 12; u++) if (plan->two[u].x != NIL && met.insert({plan->two[u].x, plan->two[u].y}).second) shaft(plan->two[u], plan->single, u / 3);
    for (size_t u = 0; u < 4; u++) shaft(plan->one[u], !plan->single, u);
    for (auto& c : k.cols) if (!c.low && c.lev > wide + 1) {  // 已经露头、又不在假设里的塔：换掉还没露头的里最近的一摞
      if (std::any_of(tower.begin(), tower.end(), [&](const Shaft& q) { return std::abs(q.x - c.x) < TILE && std::abs(q.y - c.y) < TILE && (q.lev - c.lev) % 2 == 0; })) continue;
      Shaft* old = nullptr; auto far = [&](const Shaft& q) { return std::abs(q.x - c.x) + std::abs(q.y - c.y); };
      for (auto& q : tower) if (q.lev <= wide && (!old || far(q) < far(*old))) old = &q;
      if (old) *old = {c.x, c.y, c.lev}; else tower.push_back({c.x, c.y, c.lev});
    }
  } else if (v.hidden) {
    sides();
    int done = 0; const int low = wide + TOWER - 4;  // 挖到这么深、下面又没有了的，算挖完的一摞
    for (auto& [at, lev] : k.reach) done += lev >= low;
    for (auto& c : k.cols) if (!c.low && c.lev > wide) { tower.push_back({c.x, c.y, c.lev}); done -= c.lev >= low; }  // 已经露头的塔
    if (int(tower.size()) + done < COLUMNS - 1) {  // 还没露全：从眼前的位置里挑靠中间的，带一点随机
      std::vector<std::pair<double, int>> order;
      for (size_t i = 0; i < k.cols.size(); i++) if (auto& c = k.cols[i]; !c.low && c.lev <= wide) order.push_back({c.score + 8 * r.real() + 4 * c.lev, int(i)});
      std::sort(order.rbegin(), order.rend());
      for (auto& [score, i] : order) {
        auto& c = k.cols[size_t(i)]; int lev = c.lev; while (lev + 2 <= wide) lev += 2;
        bool ok = int(tower.size()) + done < COLUMNS; for (auto& q : tower) ok = ok && !((q.lev - lev) % 2 == 0 && Board::overlap({q.x, q.y, 0}, {c.x, c.y, 0}));
        if (ok) tower.push_back({c.x, c.y, lev});
      }
    }
    for (int lev = 2; lev <= wide; lev++) {  // 大片：和同层已有的牌对齐的格子，凡是看不见的几乎都有牌；最后一层稀一些
      auto& here = at[size_t(lev)]; const std::vector<Pos> base = !here.empty() ? here : lev > 2 ? at[size_t(lev) - 2] : at[1]; if (base.empty()) continue;
      int off = here.empty() && lev == 2 ? 4 : 0;
      for (int y = k.top - 8; y <= k.end + 8; y += 4) for (int x = 0; x <= 56; x += 4) {
        if (!k.buries(x, y, lev) || clash(x, y, lev) || !clash(x, y, lev - 1)) continue;
        const Pos* near = &base[0]; auto far = [&](const Pos& q) { return std::abs(q.x - x) + std::abs(q.y - y); };
        for (auto& q : base) if (far(q) < far(*near)) near = &q;
        if ((near->x + off - x) % TILE || (near->y + off - y) % TILE) continue;
        if (k.foggy(x, y) || r.real() < (lev < wide ? 0.95 : 0.65)) add(x, y, lev);
      }
    }
  }
  // 暗的牌上面一定压着东西。要是还没有，就在露出“认不出的牌”的地方补一张
  for (int i = 0; i < known; i++) if (!v.lit[i]) {
    const Pos q = b.pos[i]; const int lev = deep[size_t(i)], from = k.L.lev[i]; bool on = false; for (auto& o : b.pos) on = on || (o.z > q.z && Board::overlap(o, q)); if (on) continue;
    int bx = q.x, by = q.y, most = -1000;
    for (int dx = -4; dx <= 4; dx += 4) for (int dy = -4; dy <= 4; dy += 4) if (int x = q.x + dx, y = q.y + dy, w = 0; (dx || dy) && Site::inside(x, y) && Site::inside(x + 7, y + 7)) {
      Site::quarters(x, y, [&](size_t c) { w += k.mist[c] ? 4 : k.roof[c] < from ? 1 : -3; });
      for (int j = 0; j < known; j++) if (v.lit[j] && deep[size_t(j)] >= lev && Board::overlap(b.pos[j], {x, y, 0})) w -= 50;
      if (w > most) most = w, bx = x, by = y;
    }
    add(bx, by, lev - 1);
  }
  if (!stacks) from = b.pos.size();
  if (!stacks && !plan) {   // 没有套路可照：每一摞一样深，总张数差不多就行
    const int want = std::max(k.least, k.many(r)) - k.used;
    for (int lev = 2; lev < DEPTH && int(b.pos.size()) < want; lev++) for (auto& c : tower) if (c.lev < lev && (lev - c.lev) % 2 == 0) { if (!clash(c.x, c.y, lev) && int(b.pos.size()) < want) add(c.x, c.y, lev); c.lev = lev; }
  } else if (!stacks) for (int lev = 2; lev <= bottom; lev++) for (auto& c : tower) if (lev > wide - c.up && lev <= std::max(bottom - c.up, k.deep) && c.lev < lev && (lev - c.lev) % 2 == 0) { if (!clash(c.x, c.y, lev)) add(c.x, c.y, lev); c.lev = lev; }

  // 三张成组是游戏规则，各种图案分到的组数相近只是发牌假设。
  // 少数图案特别多时，均分法会凭空加出几十张牌。若已见的牌塔与均分推断差了
  // 好几层，保留几何推断，只在最后补齐各图案的三张余数。
  const int geometry = k.used + int(b.pos.size());
  const double demand = std::max({double(k.least), 3. * law.groups, 3. * k.upperMean * law.nominal});
  // 只在组数高于常见范围、差距超过两整层容量的候选上放宽。其它候选仍按均分估计。
  const bool skewed = k.unequal || (plan && v.hidden < 0 && k.distinct >= 8 &&
      3 * k.peak * law.nominal > Site::TYPICAL + Site::SIGMA && demand > geometry + 2 * COLUMNS);
  // 猜出来的总张数比下限还少，说明塔比想的深：每一摞接着往下接，接到够为止。真实的张数多半比下限再多一点，多多少随机
  if (!skewed && !stacks && v.hidden < 0 && k.used + int(b.pos.size()) < k.least) {
    const int want = k.least - int(std::log(1 - r.real()) * 0.15 * (k.least - k.used));
    for (int lev = bottom + 1; lev < DEPTH && k.used + int(b.pos.size()) < want; lev++)
      for (auto& c : tower) if (c.lev < lev && (lev - c.lev) % 2 == 0) { if (!clash(c.x, c.y, lev) && k.used + int(b.pos.size()) < want) add(c.x, c.y, lev); c.lev = lev; }
  }

  if (!stacks) to = b.pos.size();
  // 从图案反推出了总数，编出来的又差得太多：从最深的去掉，或者每一摞一样地往下接
  if (!skewed && law.groups > 0 && v.hidden < 0 && std::abs((k.used + int(b.pos.size())) / 3.0 - law.groups) > 2 * law.slack) {
    const int want = std::max(k.least, 3 * int(std::lround(law.groups + law.slack * (r.real() - r.real())))) - k.used;
    if (const size_t cut = std::min(to - from, size_t(std::max(0, int(b.pos.size()) - want))); cut) { const auto a = long(to - cut), z = long(to); b.pos.erase(b.pos.begin() + a, b.pos.begin() + z); s.type.erase(s.type.begin() + a, s.type.begin() + z); }
    for (int lev = 2; lev < DEPTH && int(b.pos.size()) < want; lev++) for (auto& c : tower) if (c.lev < lev && (lev - c.lev) % 2 == 0) { if (!clash(c.x, c.y, lev) && int(b.pos.size()) < want) add(c.x, c.y, lev); c.lev = lev; }
  }

  // 规律发牌时，前几种已近收齐，下层的图案却可能还没出现。仅当两批明显分开、
  // 牌塔还有往下接的地方，才用上层组数纠正严重的低估；已知总数、洗牌、矮堆均不动。
  if (!skewed && v.hidden < 0 && law.sure && !v.mixed && plan && k.upperMean && k.distinct < law.nominal
      && 4 * k.upper >= law.nominal && 2 * k.upper <= law.nominal + 1) {
    const int floor = 3 * int(std::floor((law.nominal - 0.5) * k.upperMean)) - k.used;
    if (int(b.pos.size()) + 12 < floor) {
      const int want = floor - 3 * r.below(4);
      for (int lev = bottom + 1; lev < DEPTH && int(b.pos.size()) < want; lev++)
        for (auto& c : tower) if (c.lev < lev && (lev - c.lev) % 2 == 0 && int(b.pos.size()) < want && !clash(c.x, c.y, lev)) add(c.x, c.y, lev);
    }
  }

  // 张数：知道总数就按总数；而且每种图案都要能凑齐，总数是 3 的倍数
  auto deepen = [&] {
    if (tower.empty()) for (auto& c : k.cols) tower.push_back({c.x, c.y, c.lev});
    if (tower.empty()) for (int i = 0; i < known; i++) tower.push_back({b.pos[i].x, b.pos[i].y, deep[size_t(i)]});
    if (tower.empty()) return false;
    for (int go = 0; go < DEPTH; go++) { auto& c = tower[size_t(r.below(int(tower.size())))]; if (add(c.x, c.y, c.lev += 2)) return true; }   // 正上方不能放，就换一摞、再深一点
    return false;
  };
  if (v.hidden >= 0) {
    while (int(b.pos.size()) > sure + v.hidden) { b.pos.pop_back(); s.type.pop_back(); }  // 塔是一层层往下加的，所以先去掉最深的
    while (int(b.pos.size()) < sure + v.hidden && deepen()) {}
  }
  std::array<int, MAXT> n = k.seen; int blank = 0, need = 0; for (int t : s.type) if (t == UNKNOWN) blank++; else n[size_t(t)]++;
  for (int q : n) need += (3 - q % 3) % 3;
  while ((blank < need || (k.used + int(b.pos.size())) % 3) && deepen()) blank++;
  const size_t back = v.last >= 0 ? size_t(known + v.last) : 0; bool undo = v.last >= 0;   // 能撤回的那张也放进来，只是标成已经拿走。上面要是还压着编出来的牌（层数猜错了），这一副就当作撤不回来
  if (undo) for (auto& q : b.pos) undo = undo && !(q.z > -deep[back] && Board::overlap(q, k.all[back]));
  if (undo) {
    const size_t i = back; b.pos.push_back({k.all[i].x, k.all[i].y, -deep[i]}); s.type.push_back(v.lastType); s.used[size_t(v.lastType)]--;
  }
  // 为弥补漏识临时补出的牌位不能拿来证明必胜。
  g.uncertain = g.blind || int(b.pos.size()) - int(undo) != sure;
  b.build(); s.gone.assign(size_t(b.n), 0); if (undo) s.gone[size_t(s.last = b.n - 1)] = 1;

  // 拿走的牌原来在从下往上第几层：眼前的和编出来的牌都在它们下面。从低到高一张张摞上去，记下每个格子现在摞到第几层
  if (v.pastType.size() == v.past.size() && !s.mixed) {
    constexpr int WIDE = 96, TALL = 144, EDGE = 16; std::vector<uint8_t> top(size_t(WIDE * TALL), 0); std::vector<std::pair<int, int>> order; g.past.reserve(v.past.size());
    auto spot = [&](const Pos& q) { const int x = q.x + EDGE, y = q.y + EDGE; return x < 0 || y < 0 || x + TILE > WIDE || y + TILE > TALL ? nullptr : &top[size_t(y * WIDE + x)]; };
    auto lay = [&](uint8_t* c, int h) { for (int row = 0; row < TILE; row++) std::memset(c + row * WIDE, h, TILE); };
    for (int i = 0; i < b.n; i++) if (!s.gone[size_t(i)]) order.push_back({b.height[size_t(i)], i});
    std::sort(order.begin(), order.end()); for (auto [h, i] : order) if (auto* c = spot(b.pos[size_t(i)])) lay(c, h);
    order.clear(); for (int i = 0; i < int(v.past.size()); i++) if (i != v.last) order.push_back({-deep[size_t(known + i)], i});
    std::sort(order.begin(), order.end());
    for (auto [deep, i] : order) if (auto* c = spot(k.all[size_t(known + i)])) {
      uint8_t h = 0; for (int row = 0; row < TILE; row++) for (int col = 0; col < TILE; col++) h = std::max(h, c[row * WIDE + col]);
      lay(c, h + 1); g.past.push_back({v.pastType[size_t(i)], h + 1});
      g.pastAt.push_back(k.all[size_t(known + i)]);
    }
  }
  return g;
}

// 先推断下面的塔在哪（慢），再照着它编出很多种可能的牌位（快）。每次编的都不一样；每一种的前 view.pos.size() 张就是眼前的牌，顺序不变。
// memory：把上一次的推断接着用，用完换成这一次的；空的也行
struct Muse {
  static constexpr double STRANGE = -25;   // 塔和见过的牌差得这么远，说明这一关不是这个套路。真实牌位里合套路的都在 -20 以上
  Site site; Rng r; int threads; std::vector<Tower> crowd; std::vector<Stacks> stacks;
  Muse(const View& view, uint64_t seed, int threads = 1, std::vector<Tower>* memory = nullptr, const Law& law = {}) : site(view, false, law), r(seed), threads(threads) {
    if (view.hidden && site.plain) ponder();
    else if (view.hidden && site.deep) {
      crowd = site.infer(r, threads, memory);   // 一种都不像的，也当作没有大片，一块一块地猜高矮
      if (std::none_of(crowd.begin(), crowd.end(), [](const Tower& t) { return t.tall > STRANGE; })) site = Site(view, true, law), ponder();
    }
  }
  // 没有大片的关卡：先随便想一批高矮，按有多说得通重新抽一遍，再各自改几步
  void ponder() {
    constexpr int CROWD = 128; std::vector<Rng> dice; for (int i = 0; i < CROWD; i++) dice.emplace_back(r.next());
    Site::Scores memo;
    std::vector<Stacks> many(CROWD); share(threads, CROWD, [&](int i) { many[size_t(i)] = site.imagine(dice[size_t(i)], &memo); });
    std::vector<double> w; double top = -1e300, sum = 0, run = 0; for (auto& s : many) top = std::max(top, w.emplace_back(site.odds(s))); for (auto& x : w) sum += x = std::exp(x - top);
    const double at = r.real(); for (size_t i = 0; i < many.size(); i++) { run += w[i] / sum * CROWD; while (int(stacks.size()) < CROWD && at + double(stacks.size()) < run) stacks.push_back(many[i]); }
    while (int(stacks.size()) < CROWD) stacks.push_back(many.back());
    share(threads, CROWD, [&](int i) { site.ponder(stacks[size_t(i)], dice[size_t(i)], &memo); });
  }
  std::vector<Guess> operator()(int many, const Law& law = {}) {
    if (!site.v.hidden) many = 1;     // 全都知道的，不用编第二种
    std::vector<Rng> dice; for (int i = 0; i < many; i++) dice.emplace_back(r.next());
    std::vector<Guess> gs(static_cast<size_t>(many));
    share(threads, many, [&](int i) {
      Rng& q = dice[size_t(i)]; if (!stacks.empty()) { gs[size_t(i)] = compose(site, q, nullptr, &stacks[size_t(q.below(int(stacks.size())))], law); return; }
      const Tower* t = crowd.empty() ? nullptr : &crowd[size_t(q.below(int(crowd.size())))];
      gs[size_t(i)] = compose(site, q, t && t->tall > STRANGE ? t : nullptr, nullptr, law);
    });
    return gs;
  }
};

}  // namespace sheep
