// 随机生成结构接近真实第二关的牌局，供离线测试和调参使用。
//
// 四分之三照近期每天第二关的套路（daily），其余是结构更随意的（modern）和 2022 年那种“高塔 + 外圈散牌”的老式关卡（classic），
// 用来检查求解器离开套路时会不会失灵。
#pragma once
#include <string>
#include <map>
#include <set>
#include "core.hpp"

namespace sheep {

struct Level { Board b; std::vector<int> type; int types = 15; int layers = 0; };

struct Builder {
  std::vector<Pos> ps;
  bool free(int x, int y, int z) const {
    for (auto& p : ps) if (p.z == z && Board::overlap(p, {x, y, z})) return false;
    return true;
  }
  void one(int x, int y, int z) { if (x >= 0 && y >= 0 && x <= 56 && y <= 72 && free(x, y, z)) ps.push_back({x, y, z}); }
  void pair(int x, int y, int z) { one(x, y, z); if (56 - x != x) one(56 - x, y, z); }  // 左右对称
};

using Spot = std::pair<int, int>;

// 左半边（含中线）从 (ox,oy) 开始、间距 8 的格点里随机取 k 个
inline std::vector<Spot> pick(Rng& r, int ox, int oy, int x0, int y0, int y1, int k) {
  std::vector<Spot> all;
  for (int x = ox; x <= 28; x += 8) for (int y = oy; y <= y1; y += 8) if (x >= x0 && y >= y0) all.push_back({x, y});
  for (int i = 0; i < int(all.size()); i++) std::swap(all[i], all[i + r.below(int(all.size()) - i)]);
  if (int(all.size()) > k) all.resize(k);
  return all;
}

// 近期的套路，规律来自 6 份公开的真实牌位（219~264 张、22~26 层、15 种图案）：4 个塔单元叠 19 层，
// 上面几层大片刚好盖住下一层，越往上越宽；两个下角有小堆，正下方有两摞每张只错开 1/8 的盲堆。
// 这样造出来的关卡不用筛选，难度就和真实牌位一样：快速策略平均差 3.7~4.3 个道具，真实的是 3.5~4.6。
inline void daily(Builder& b, Rng& r) {
  int x = 16 + 4 * r.below(2), y0 = 12 + 4 * r.below(2), y1 = y0 + 20, tilt = 4 * (r.below(3) - 1); bool two = r.below(5) < 3, twin = r.below(3) == 0;
  auto unit = [&](int ux, int uy, int side, int z) {  // “一张”和夹着它的“两张”，一层一层交替
    if ((z % 2 == 1) == two) { b.one(ux + 4, uy + side * tilt, z); b.one(ux - 4, uy - side * tilt, z); } else b.one(ux, uy, z);
  };
  for (int z = 1; z <= 19; z++) for (int y : {y0, y1}) { unit(x, y, 1, z); unit(56 - x, y, twin ? 1 : -1, z); }  // 右边是左边的镜像或平移
  const int wide = 3 + (r.below(4) + 1) / 2; const double keep[] = {0.25, 0.7, 0.9, 1.0, 1.0};
  for (int k = 0; k < wide; k++) {
    int z = 20 + k; std::set<Spot> spots; for (auto& p : b.ps) if (p.z == z - 1 && p.y <= 48) for (int dx : {-4, 4}) for (int dy : {-4, 4}) if (p.y + dy <= 48) spots.insert({p.x + dx, p.y + dy});
    for (auto [px, py] : spots) if (px <= 28 && r.real() < keep[wide - 1 - k]) { b.one(px, py, z); if (spots.count({56 - px, py})) b.one(56 - px, py, z); }
    for (auto [px, py] : spots) if (px > 28 && !spots.count({56 - px, py}) && r.real() < keep[wide - 1 - k]) b.one(px, py, z);
  }
  int len = 10 + r.below(4); for (int k = 0; k < len; k++) b.pair(24, 72 - len + k, k + 1);
  for (int y : {56, 64}) { b.pair(4, y, 1); b.pair(12, y, 1); b.pair(4, y, 3); b.pair(12, y, 3); }
  b.pair(8, 60, 2);
}

inline void modern(Builder& b, Rng& r) {
  int tower = 15 + r.below(8);  // 窄塔层数
  // 塔的两种图形：一种 2 张、一种 4 张（左半边），错开半张
  int ex = 16 + 4 * r.below(2), ey = 12 + 4 * r.below(3), gap = 16 + 4 * r.below(2);
  std::vector<Spot> even = {{ex, ey}, {ex, ey + gap}}, odd;
  for (auto [x, y] : even) {
    if (r.below(4)) { odd.push_back({x + 4, y - 4}); odd.push_back({x - 4, y + 4}); }
    else { odd.push_back({x - 4, y - 4}); odd.push_back({x + 4, y + 4}); }
  }
  for (int z = 1; z <= tower; z++) for (auto [x, y] : (z & 1 ? odd : even)) b.pair(x, y, z);
  // 顶部大片：每层错开半张，逐层随机挖掉几张。最底下一层对齐哪边很关键：
  // 和塔对齐时外圈几乎没有能直接点的牌，这样的关难得多，真实样例就是这种，所以多生成一些
  int wide = 3 + r.below(2), z = tower + 1, phase = r.below(4) == 0;
  for (int k = 0; k < wide; k++, z++) {
    bool shift = (k + phase) & 1; bool last = k == wide - 1;
    int ox = shift ? 0 : 4, oy = shift ? 4 : 0;
    int want = last && r.below(2) ? 1 + r.below(3) : 12 + r.below(7);
    for (auto [x, y] : pick(r, ox, oy, 8, 0, 44, want)) b.pair(x, y, z);
  }
  // 正中底部的两摞盲堆
  int len = 9 + r.below(4);
  for (int k = 0; k < len; k++) b.pair(24, 72 - len + k - (r.below(1)), k + 1);
  // 两个下角
  for (int y : {56, 64}) { b.pair(4, y, 1); b.pair(12, y, 1); b.pair(4, y, 3); b.pair(12, y, 3); }
  b.pair(8, 60, 2); if (r.below(2)) b.pair(16, 60, 2);
}

inline void classic(Builder& b, Rng& r) {
  int ax = r.below(2) ? 4 : 0, ay = 4 + 4 * r.below(2), bx = 4 - ax, by = ay + 4 * r.below(2);
  auto A = pick(r, ax, ay, 16, 4, 56, 5), B = pick(r, bx, by, 16, 4, 56, 5);
  auto A2 = pick(r, ax, ay, 20, 16, 36, 2), B2 = pick(r, bx, by, 20, 16, 36, 1);
  int z = 1, core = 12 + r.below(6), top = 8 + r.below(8);
  for (int k = 0; k < core; k++, z++) for (auto [x, y] : (k & 1 ? B : A)) b.pair(x, y, z);
  for (int k = 0; k < top; k++, z++) for (auto [x, y] : (k & 1 ? B2 : A2)) b.pair(x, y, z);
  int len = 8 + r.below(4);
  for (int k = 0; k < len; k++) b.pair(4, 56 + k, k + 1);
  for (int t = 0; t < 14; t++) { int x = 4 * r.below(4), y = 4 * r.below(12); b.pair(x, y, 1 + r.below(2)); }
}

// 见多识广用的：塔、大片、小堆、盲堆都按真实牌位里见过的样式随机搭，变化比 daily 大得多。
// 学出来的价值网络要在这种牌位上练，否则只认得 daily 那一种样子，换到真实牌位上反而更差。
inline void varied(Builder& b, Rng& r) {
  static constexpr int SHAPE[8][4] = {{4, 0, -4, 0}, {4, -4, -4, 4}, {4, 4, -4, -4}, {0, 4, 0, -4}, {-4, -4, 4, -4}, {-4, 4, 4, 4}, {-4, -4, -4, 4}, {4, -4, 4, 4}};
  auto one = [&](std::initializer_list<int> w) { int sum = 0; for (int x : w) sum += x; int k = r.below(sum), i = 0; for (int x : w) { if ((k -= x) < 0) return i; i++; } return 0; };
  auto beta = [&](double p, double q) { return q == 1 ? std::pow(r.real(), 1 / p) : 1 - std::pow(r.real(), 1 / q); };  // 只用到 p、q 里有一个是 1 的
  std::set<Spot> two, single;
  for (;;) {  // 塔
    two.clear(); single.clear(); int shape = one({5, 3, 3, 2}), kind = one({4, 3, 3}), drop = r.below(5) ? 0 : 4 * (r.below(11) - 5), y0 = 4 * r.below(6), gap = 8 + 4 * one({4, 1, 5, 3, 2, 3}), ys[2] = {y0, y0 + gap}, xs[2], sh[2];
    xs[0] = 12 + 4 * one({1, 3, 3, 1}); xs[1] = r.below(4) ? xs[0] : 12 + 4 * one({1, 3, 3, 1}); for (int& q : sh) q = r.below(6) ? shape : r.below(8);
    bool ok = true;
    for (int u = 0; u < 4; u++) {
      const int k = u & 1, *q = SHAPE[sh[k]], sx = u >= 2 && kind != 2 ? -1 : 1, sy = u >= 2 && kind == 1 ? -1 : 1, x = u < 2 ? xs[k] : 56 - xs[k], y = (u >= 2 && kind == 1 ? ys[1 - k] : ys[k]) + (u >= 2 ? drop : 0);
      single.insert({x, y}); two.insert({x + sx * q[0], y + sy * q[1]}); two.insert({x + sx * q[2], y + sy * q[3]});
    }
    for (auto* s : {&two, &single}) for (auto& p : *s) { ok = ok && p.first >= 0 && p.first <= 56 && p.second >= 0 && p.second <= 48; for (auto& q : *s) ok = ok && (p == q || std::abs(p.first - q.first) >= TILE || std::abs(p.second - q.second) >= TILE); }
    if (ok && single.size() == 4 && two.size() >= 7) break;
  }
  const int tall = 18 + r.below(3), first = r.below(2); for (int z = 1; z <= tall; z++) for (auto [x, y] : (z + first) % 2 ? two : single) b.one(x, y, z);
  std::set<Spot> low = (tall + first) % 2 ? two : single; const int wide = 3 + one({5, 7, 5, 2, 1}), last = 40 + 4 * r.below(4);
  const bool mirror = r.below(5) > 0;
  for (int k = 1; k <= wide; k++) {  // 大片
    const int way = one({16, 2, 2, 2}); std::set<Spot> can;
    for (auto [x, y] : low) for (int dx : {-4, 0, 4}) for (int dy : {-4, 0, 4}) { if (!dx && !dy) continue; if (way == 0 ? !dx || !dy : way == 1 ? !dx || dy : way == 2 ? dx || !dy : false) continue; if (x + dx >= 0 && x + dx <= 56 && y + dy >= 0 && y + dy <= last) can.insert({x + dx, y + dy}); }
    double full = k == 1 ? beta(9, 1) : k == 2 ? beta(4, 1) : k == 3 ? beta(2, 1) : beta(1, 1.5); std::vector<Spot> order(can.begin(), can.end()); for (int i = int(order.size()); i > 1; i--) std::swap(order[size_t(i - 1)], order[size_t(r.below(i))]);
    int lo = 99, hi = -1, up = 99, down = -1; for (auto [x, y] : can) lo = std::min(lo, x), hi = std::max(hi, x), up = std::min(up, y), down = std::max(down, y);
    const bool neat = r.below(2); const int cutX = neat && r.below(2) ? 1 : 0, cutUp = neat && r.below(3) == 0, cutDown = neat && r.below(3) == 0, hole = neat && r.below(3) == 0 ? 4 * r.below(4) : -1; if (neat) full = 0.6 + 0.4 * full;  // 整齐地去掉一圈边、或者中间挖空
    std::set<Spot> here; auto put = [&](Spot p) { for (auto& q : here) if (std::abs(p.first - q.first) < TILE && std::abs(p.second - q.second) < TILE) return; here.insert(p); };
    for (auto p : order) {
      auto [x, y] = p; if ((cutX && (x == lo || x == hi)) || (cutUp && y == up) || (cutDown && y == down) || (hole >= 0 && std::abs(x - 28) <= hole && y > up && y < down)) continue;
      if (r.real() >= (mirror && x != 28 ? std::sqrt(full) : full) && !(neat && full > 0.9)) continue;
      put(p); if (mirror && can.count({56 - x, y})) put({56 - x, y});
    }
    if (here.size() < 2) for (auto p : order) put(p);
    for (auto [x, y] : here) b.one(x, y, tall + k); low = here;
  }
  // 牌堆以外的地方：盲堆和小堆，左右对称，互相不挨着
  auto clear = [&](int x, int y) { if (x < 0 || x > 24 || y < 0 || y > 68) return false; for (auto& p : b.ps) if (std::abs(p.x - x) < TILE && std::abs(p.y - y) < TILE) return false; return true; };
  auto place = [&](const std::vector<std::array<int, 3>>& piece) { for (auto& p : piece) if (!clear(p[0], p[1])) return false; for (auto& p : piece) b.pair(p[0], p[1], p[2]); return true; };
  for (int go = 0, len = 10 + r.below(3); go < 60; go++) {
    const int way = one({3, 5, 3, 1}); int x = way == 0 ? 24 : way == 2 ? 4 : 4 * r.below(2) + 0, y = way == 2 ? 56 + 4 * r.below(4) : 40 + 4 * r.below(4); if (way == 3) y = 0; if (go > 40) x = 4 * r.below(7), y = 4 * r.below(15);
    std::vector<std::array<int, 3>> p; for (int k = 0; k < len; k++) p.push_back({x + (way == 2 ? k : 0), y + (way == 2 ? 0 : k), k + 1}); if (place(p)) break;
  }
  const int want = 219 + 3 * r.below(16);
  for (int go = 0; go < 400 && int(b.ps.size()) < want - 5; go++) {
    std::vector<std::array<int, 3>> p; const int x = 4 * r.below(7), y = 4 * r.below(18), flip = r.below(2); auto add = [&](int dx, int dy, int z) { p.push_back({x + (flip ? dy : dx), y + (flip ? dx : dy), z}); };
    switch (one({3, 3, 3, 3, 2, 2, 3})) {
      case 0: { int n = 3 + r.below(3); for (int k = 0; k < n; k++) add(0, 4 * k, k + 1); break; }                                                       // 阶梯
      case 1: { int n = 2 + r.below(3); for (int k = 0; k < n; k++) { if (k % 2 == 0) add(0, 0, k + 1), add(8, 0, k + 1); else add(4, 0, k + 1); } break; }  // 两张夹一张
      case 2: { int n = 3 + r.below(3), d = 4 * r.below(2); for (int k = 0; k < n; k++) add(k % 2 * 4, k % 2 * d, k + 1); break; }                         // 之字
      case 3: { const bool wideMid = r.below(2); for (int z : {1, 3}) for (int dx : {0, 8}) for (int dy : {0, 8}) add(dx, dy, z); add(4, 4, 2); if (wideMid) add(12, 4, 2); break; }
      case 4: { for (int z : {1, 3}) for (int dx : {0, 8, 16}) add(dx, 0, z); add(4, 0, 2); add(12, 0, 2); break; }
      case 5: add(0, 0, 1); add(0, 8, 1); add(-4, 4, 2); add(4, 4, 2); add(8, 8, 3); if (r.below(2)) add(4, 4, 4); break;
      default: { int dx = r.below(2) ? 4 : -4, dy = 4 * (r.below(3) - 1); add(0, 0, 1); add(dx, dy, 2); add(0, 0, 3); }
    }
    if (int(b.ps.size()) + 2 * int(p.size()) <= want + 2) place(p);
  }
}

inline Level makeShape(Rng& r, int types, void (*build)(Builder&, Rng&)) {
  for (;;) {
    Builder b; build(b, r);
    auto& ps = b.ps;
    while (ps.size() % 3) ps.erase(ps.begin() + r.below(int(ps.size())));
    int n = int(ps.size());
    if (n < 219 || n > 285) continue;
    Level L; L.types = types; L.b.pos = ps; L.b.build();
    std::set<int> zs; for (auto& p : ps) zs.insert(p.z);
    L.layers = int(zs.size());
    return L;
  }
}

inline void dealEven(Level& L, Rng& r) {  // 各图案组数尽量接近，位置完全随机
  int n = L.b.n; std::vector<int> bag; int g0 = r.below(L.types);
  for (int g = 0; g < n / 3; g++) bag.insert(bag.end(), 3, (g + g0) % L.types);
  L.type.resize(n);
  for (int i = 0; i < n; i++) { std::swap(bag[i], bag[i + r.below(n - i)]); L.type[i] = bag[i]; }
}

// 真实关卡的发牌套路（真机上见过两局，都是 2026-12-25 的第二关）：上面几层只用少数几种图案，每三张都在同一层，每层除以 3 剩下的一两张用别的图案；
// 下面的塔、小堆和盲堆用其余的图案，三张大多相隔不到两层。mix：下面的部分打乱得多厉害，单位是张
inline void dealReal(Level& L, Rng& r, double mix) {
  const int n = L.b.n, T = L.types, G = n / 3; std::vector<int> name(static_cast<size_t>(T)), much(static_cast<size_t>(T), G / T); L.type.assign(size_t(n), 0);
  for (int t = 0; t < T; t++) { name[size_t(t)] = t; std::swap(name[size_t(t)], name[size_t(r.below(t + 1))]); }
  for (int k = 0; k < G % T; k++) much[size_t((k * T) / std::max(1, G % T))]++;
  const int few = std::max(1, T * 2 / 5 + r.below(3) - 1); std::vector<int> top, low;   // 上面用哪几种
  auto mixed = [&](std::vector<int>& v) { for (int k = int(v.size()); k > 1; k--) std::swap(v[size_t(k - 1)], v[size_t(r.below(k))]); };
  for (int t = 0; t < T; t++) for (int k = 0; k < much[size_t(t)]; k++) (t < few ? top : low).push_back(name[size_t(t)]);
  mixed(top); mixed(low); std::map<int, std::vector<int>> layer; std::vector<int> rest; for (int i = 0; i < n; i++) layer[L.b.height[size_t(i)]].push_back(i);
  for (auto it = layer.rbegin(); it != layer.rend(); ++it) {
    auto& v = it->second; mixed(v); size_t k = 0;
    for (; k + 3 <= v.size() && !top.empty(); k += 3) { for (size_t q = k; q < k + 3; q++) L.type[size_t(v[q])] = top.back(); top.pop_back(); }
    rest.insert(rest.end(), v.begin() + long(k), v.end());
  }
  for (int t : top) low.push_back(t);
  std::vector<std::pair<double, int>> line; auto gauss = [&] { return std::sqrt(-2 * std::log(r.real() + 1e-12)) * std::cos(6.283185307 * r.real()); };
  for (size_t g = 0; g < low.size(); g++) for (int k = 0; k < 3; k++) line.push_back({double(3 * g) + k + mix * gauss(), low[g]});
  std::sort(line.begin(), line.end()); for (size_t k = 0; k < rest.size(); k++) L.type[size_t(rest[k])] = line[k].second;
}

// 别的可能的发牌规律，用来检验会不会只适合一种规律。w：打乱的宽度（张）
inline void dealOther(Level& L, Rng& r, const std::string& rule, double w) {
  const int n = L.b.n, T = L.types, G = n / 3; std::vector<int> name(static_cast<size_t>(T)), id(static_cast<size_t>(n)); L.type.assign(size_t(n), 0);
  for (int t = 0; t < T; t++) { name[size_t(t)] = t; std::swap(name[size_t(t)], name[size_t(r.below(t + 1))]); }
  std::vector<double> key(static_cast<size_t>(n)); for (int i = 0; i < n; i++) id[size_t(i)] = i, key[size_t(i)] = -L.b.height[size_t(i)] + 0.9 * r.real();
  std::sort(id.begin(), id.end(), [&](int x, int y) { return key[size_t(x)] < key[size_t(y)]; });   // 从上到下，同一层里随机
  auto gauss = [&] { return std::sqrt(-2 * std::log(r.real() + 1e-12)) * std::cos(6.283185307 * r.real()); };
  std::vector<int> groups; for (int g = 0; g < G; g++) groups.push_back(name[size_t(g % T)]);
  auto mixed = [&](std::vector<int>& v, int a, int b) { for (int k = b; k > a + 1; k--) std::swap(v[size_t(k - 1)], v[size_t(a + r.below(k - a))]); };
  std::vector<int> bag;
  if (rule == "two") {   // 上面四成只用 6 种，下面用其余的；各自完全随机
    const int up = G * 2 / 5; for (int g = 0; g < G; g++) for (int k = 0; k < 3; k++) bag.push_back(g < up ? name[size_t(g % 6)] : name[size_t(6 + g % (T - 6))]);
    mixed(bag, 0, 3 * up); mixed(bag, 3 * up, 3 * G);
  } else {
    mixed(groups, 0, G); for (int t : groups) for (int k = 0; k < 3; k++) bag.push_back(t);
    if (rule == "seg") for (int a = 0; a < 3 * G; a += int(w)) mixed(bag, a, std::min(3 * G, a + int(w)));   // 每 w 张一段，段里完全打乱
    if (rule == "all" || rule == "noise") {
      std::vector<std::pair<double, int>> line; for (int k = 0; k < 3 * G; k++) line.push_back({k + (rule == "all" ? w : 10.) * gauss(), bag[size_t(k)]});
      std::sort(line.begin(), line.end()); for (int k = 0; k < 3 * G; k++) bag[size_t(k)] = line[size_t(k)].second;
      if (rule == "noise") { std::vector<int> pick; for (int k = 0; k < 3 * G; k++) if (r.real() < w) pick.push_back(k); std::vector<int> v; for (int k : pick) v.push_back(bag[size_t(k)]); mixed(v, 0, int(v.size())); for (size_t k = 0; k < pick.size(); k++) bag[size_t(pick[k])] = v[k]; }   // 掺进 w 这么多完全随机的
    }
  }
  while (int(bag.size()) < n) bag.push_back(name[0]);
  for (int k = 0; k < n; k++) L.type[size_t(id[size_t(k)])] = bag[size_t(k)];
}

// 有规律、但不知道是哪种规律：几种里随便挑一种，乱的程度也随便
inline void dealMixed(Level& L, Rng& r) {
  const int k = r.below(10); if (k < 3) dealReal(L, r, 5 + 60 * r.real()); else if (k < 7) dealOther(L, r, "all", 4 + 26 * r.real()); else if (k < 9) dealOther(L, r, "seg", 15 + 45 * r.real()); else dealOther(L, r, "noise", 0.1 + 0.3 * r.real());
}

// 环境变量 DEAL 没写：图案位置完全随机；DEAL=数字：真实套路，数字是打乱的程度；再写上 RULE=all/seg/noise/two，就换成 dealOther 里的那一种；RULE=mix：dealMixed
inline void deal(Level& L, Rng& r) {
  static const double mix = [] { const char* e = getenv("DEAL"); return e ? atof(e) : -1.0; }();
  static const std::string rule = getenv("RULE") ? getenv("RULE") : "";
  if (rule == "mix") dealMixed(L, r); else if (!rule.empty()) dealOther(L, r, rule, mix); else if (mix < 0) dealEven(L, r); else dealReal(L, r, mix);
}

// 用快速策略试打，估计一个形状有多难：移出 2 次、洗牌 1 次之外平均还差几个道具
inline double hardness(Level L, Rng& r, int deals) {
  static const Policy p = Policy::tuned(); Sim sim(L.b, p); double sum = 0;
  for (int g = 0; g < deals; g++) {
    dealEven(L, r);
    State s; s.gone.assign(L.b.n, 0); s.type.assign(L.b.n, UNKNOWN); s.moves = 2; s.shuffles = 1;
    std::vector<int8_t> ty(L.type.begin(), L.type.end()); sim.load(s, ty); sim.salt = r.next();
    sum += sim.playout(8);
  }
  return sum / deals;
}

// 不照套路的随机形状大多太容易，所以按难度筛：目标难度在 1~4.5 之间均匀分布。
inline Level makeLevel(Rng& r, int types = 15) {
  if (r.below(4)) return makeShape(r, types, daily);
  double want = 1.0 + 3.5 * r.real(); Level best; double gap = 1e9;
  for (int k = 0; k < 60 && gap > 0.25; k++) {
    Level L = makeShape(r, types, r.below(8) ? modern : classic); double d = std::abs(hardness(L, r, 16) - want);
    if (d < gap) { gap = d; best = std::move(L); }
  }
  return best;
}

// 训练价值网络用的牌位：样式变化大，但难度要和真实牌位差不多（快速策略平均差 3.6~4.4 个道具，这里放宽到 2.6~5.4）
inline Level makeVaried(Rng& r, int types = 15) {
  for (int k = 0;; k++) { Level L = makeShape(r, types, varied); double d = hardness(L, r, 12); if (d < 2 || d > 6) continue; d = hardness(L, r, 60); if ((d > 2.6 && d < 5.4) || k > 200) return L; }
}

}  // namespace sheep
