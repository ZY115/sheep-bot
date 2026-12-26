// 自查。check 网络权重文件；有不对的就返回 1
//   发牌：Dealer 只重发看不见的牌，应该和用同样的图案从头摆一遍（Sim::load）逐项相同
//   打分：Eye 按“点完以后变了哪几行”来算，应该和真的点下去再从头看一遍（Eye::look）用到同样的行
//   认堆：和主堆连不上的几张牌，该算主堆的要算主堆，靠在主堆边上的小堆不能算
//   对称：真机第二关的开局。左边一列只有一侧挨着主堆，但右边对称的那一列是主堆，所以它也是
//   小堆：被完全盖住的中间一层和第三层都要猜得出来，底下也不能再塞别的牌
//   规律：只看开局，就要分得清图案是照真机的规律发的、照别的规律发的，还是完全随机的；照真机的规律猜快要翻出来的牌，要比瞎猜准得多
//   翻转：塔的单元左右翻、转半圈、上下翻以后是哪一种，表里不能写错
//   柱子：没有大片、只有几根高低不同的柱子的关卡，要认得出来，还要由图案看出大约还剩几张；照套路的关卡不能误认
//   对得上：什么古怪的牌位都行，编出来的每一种都要和画面一致：亮的牌上面没有别的牌，暗的牌上面有，总张数是 3 的倍数
//   种数：洗过牌以后，以前猜的“有几种图案”要忘掉，不然会发出多一种图案的牌
//   残局：什么都看得见以后，说一定能过的，照着走就真的要能过
//   穷举：小残局和最笨的穷举逐局对答案，找到的路要真的走得完，说过不了的要真的过不了
#include <cstdio>
#include "guess.hpp"
#include "levels.hpp"
#include "screen.hpp"
#include "tree.hpp"
using namespace sheep;

static bool equal(const Sim& a, const Sim& b, int n) {
  const auto &x = a.d, &y = b.d; auto same = [](const auto& p, const auto& q, size_t k) { return !std::memcmp(p, q, k * sizeof p[0]); }; const size_t m = size_t(n);
  return same(x.type, y.type, m + 1) && same(x.cls, y.cls, m + 1) && same(x.blk, y.blk, m) && same(x.shut, y.shut, m) && same(x.vis, y.vis, m) && same(x.where, y.where, m) && x.nopen == y.nopen && same(x.open, y.open, size_t(x.nopen)) &&
         x.slot == y.slot && x.left == y.left && x.held == y.held && x.last == y.last && x.nout == y.nout && same(x.cnt, y.cnt, MAXT) && same(x.fr, y.fr, MAXT) && same(x.pk, y.pk, MAXT) && same(x.out, y.out, MAXT) && same(x.uns, y.uns, MAXT) && same(a.tot, b.tot, MAXT);
}

// 手工摆一个开局：两块大片一上一下，下面那块的右上角有两张牌和别的牌都不重叠；另有三个小堆，都只看得见第一层。
// 返回认错堆的有几张、看不见的部分猜错了几种
static std::pair<int, int> piles() {
  View v; auto add = [&](int x, int y, int lev) { v.pos.push_back({x, y, -lev}); v.type.push_back(UNKNOWN); v.pile.push_back(0); v.lit.push_back(lev == 1); };
  auto row = [&](int from, int to, int y, int lev) { for (int x = from; x <= to; x += TILE) add(x, y, lev); };
  row(0, 48, 0, 2); row(4, 44, 4, 1); row(0, 48, 8, 2);
  row(0, 24, 24, 2); row(4, 20, 28, 1); row(0, 24, 32, 2); row(4, 12, 36, 1); row(0, 40, 40, 2); row(4, 36, 44, 1);
  const size_t edge = v.pos.size(); row(32, 40, 32, 1);
  const size_t pile = v.pos.size(); row(8, 16, 16, 1); row(48, 56, 56, 1); row(48, 56, 64, 1); row(0, 16, 64, 1);   // 夹在两块中间的；右下角 2×2 的；左下角一排的
  const Site s(v); int wrong = 0, bad = 0; for (size_t i = 0; i < v.pos.size(); i++) wrong += s.main(int(i)) != (i < pile) || (i >= edge && i < pile && s.L.lev[i] != 2);
  using Set = std::multiset<std::array<int, 3>>; const Set want = {{12, 16, 2}, {8, 16, 3}, {16, 16, 3}, {52, 60, 2}, {48, 56, 3}, {56, 56, 3}, {48, 64, 3}, {56, 64, 3}, {4, 64, 2}, {12, 64, 2}, {0, 64, 3}, {8, 64, 3}, {16, 64, 3}};
  for (const Guess& g : Muse(v, 1)(32)) {
    Set got; for (size_t i = v.pos.size(); i < g.b.pos.size(); i++) if (const Pos& q = g.b.pos[i]; std::any_of(v.pos.begin() + long(pile), v.pos.end(), [&](const Pos& p) { return Board::overlap(p, q); })) got.insert({q.x, q.y, -q.z});
    bad += got != want;
  }
  return {wrong, bad};
}

// 2026 年 12 月 25 日真机第二关的开局，返回认错堆的有几张
static int column() {
  View v; std::vector<char> main; std::vector<int> want;
  auto add = [&](int x, int y, int lev, bool lit, bool big, int pile = 0) { v.pos.push_back({x, y, lit ? 0 : -lev}); v.type.push_back(UNKNOWN); v.pile.push_back(pile); v.lit.push_back(lit); main.push_back(big); want.push_back(lev); };
  for (int y = 0; y <= 64; y += 8) add(24, y, 1, true, true);
  for (int y = 4; y <= 60; y += 8) for (int x : {20, 28}) add(x, y, 2, false, true);
  for (auto [x, y] : {std::pair{12, 12}, {36, 12}, {4, 20}, {12, 20}, {36, 20}, {44, 20}}) add(x, y, 2, true, true);
  for (auto [x, y] : {std::pair{16, 0}, {8, 8}, {16, 8}, {32, 8}, {40, 8}, {8, 16}, {40, 16}, {8, 24}, {16, 24}, {40, 24}, {32, 32}, {16, 40}, {32, 40}, {16, 48}, {32, 48}, {16, 56}, {32, 56}, {16, 64}}) add(x, y, 3, false, true);
  for (auto [x, y] : {std::pair{8, 0}, {40, 32}, {8, 40}, {40, 40}, {8, 48}, {40, 48}, {8, 56}, {40, 56}, {8, 64}}) add(x, y, 3, true, true);
  for (int x : {0, 48}) { for (int y : {36, 52}) add(x, y, 1, true, false); for (int y = 32; y <= 56; y += 8) add(x, y, 2, false, false); }
  for (int y : {0, 64}) add(39, y, 1, true, false, 9);
  const Site s(v); int wrong = 0; for (size_t i = 0; i < main.size(); i++) wrong += s.main(int(i)) != bool(main[i]) || s.L.lev[i] != want[i];
  return wrong;
}

// 只看开局，分不分得清是哪种规律。返回 150 局里看错了几局
static int judged() {
  int wrong = 0;
  for (int g = 0; g < 150; g++) {
    Rng r(uint64_t(g) + 900); Level L = makeShape(r, 15, daily); const int way = g % 5; if (way < 2) dealReal(L, r, way ? 60 : 20); else if (way < 4) dealOther(L, r, way == 2 ? "all" : "seg", way == 2 ? 10 : 45); else dealEven(L, r);
    State s = fresh(L); look(L, s); Law law; bool real; const double tidy = neat({{L.b, s, {}, {}}}, 15, uint64_t(g), law, real); wrong += law.sure != (way < 2) || (way == 4 && tidy > 0.5);
  }
  return wrong;
}

// 照真机的规律猜看不见的牌：最高的 40 张，平均给真正的图案几成的可能（几何平均）。瞎猜是 1/15
static double foresee() {
  double sum = 0; int n = 0;
  for (int g = 0; g < 12; g++) {
    Rng r(uint64_t(g) + 70); Level L = makeShape(r, 15, daily); dealReal(L, r, 60); State s = fresh(L); look(L, s); const Guess now{L.b, s, {}, {}};
    std::vector<int> hid; for (int i = 0; i < L.b.n; i++) if (s.type[size_t(i)] == UNKNOWN) hid.push_back(i);
    std::sort(hid.begin(), hid.end(), [&](int a, int b) { return L.b.height[size_t(a)] > L.b.height[size_t(b)]; }); hid.resize(40);
    std::vector<std::array<int, MAXT>> met(hid.size()); Sim sim(now.b, Policy::sorted());
    for (int k = 0; k < 8; k++) { Dealer d(now, 15, sim); d.study(24, 1, true, r); for (int q = 0; q < 120; q++) { d.deal(sim, r); for (size_t i = 0; i < hid.size(); i++) met[i][size_t(sim.d.type[hid[i]])]++; } }
    for (size_t i = 0; i < hid.size(); i++) sum += std::log((met[i][size_t(L.type[size_t(hid[i])])] + 0.5) / (960 + 7.5)), n++;
  }
  return std::exp(sum / n);
}

static int turned() {
  auto cells = [](int s, int x, int y) { std::multiset<std::pair<int, int>> v; for (int k = 0; k < 6 && SHAPE[s][k] != NIL; k += 2) v.insert({x * SHAPE[s][k], y * SHAPE[s][k + 1]}); return v; };
  int wrong = 0; for (int s = 0; s < KINDS; s++) wrong += (cells(s, -1, 1) != cells(FLIP[s], 1, 1)) + (cells(s, -1, -1) != cells(TURN[s], 1, 1)) + (cells(s, 1, -1) != cells(TIP[s], 1, 1));
  return wrong;
}

// 从高的牌开始，不管槽，拿走 n 张
static void dig(const Level& L, State& s, int n, Rng& r) {
  for (look(L, s); n > 0; n--) {
    std::pair<double, int> best{-1, -1}; for (int i = 0; i < L.b.n; i++) if (!s.gone[size_t(i)] && L.b.visible(i, s.gone) == 1) best = std::max(best, {L.b.height[size_t(i)] + 6 * r.real(), i});
    if (best.second < 0) return;
    s.gone[size_t(best.second)] = 1; look(L, s);
  }
}
// 返回：没认出是柱子的有几局，柱子还剩几张平均差多少，把照套路的误认成柱子的有几局
static std::array<double, 3> pillars() {
  std::array<double, 3> bad{}; const int N = 12;
  for (int g = 0; g < 2 * N; g++) {
    Rng r(uint64_t(g) + 40); Level L; std::vector<int> id;
    if (g < N) {
      Builder b; std::array<int, 3> tall; int sum = 0; for (int& h : tall) sum += h = 22 + r.below(18);
      tall[size_t(r.below(3))] += 90 - sum;
      for (int k = 0; k < 3; k++) { const int x = 12, y = 4 + 24 * k, way = r.below(3); for (int z = 1; z <= tall[size_t(k)]; z++) if (z % 2) b.pair(x, y, z); else for (int side : {-4, 4}) b.pair(x + side, y + (way == 1 ? side : way == 2 ? -side : 0), z); }
      while (b.ps.size() % 3) b.ps.erase(b.ps.begin());
      L.types = 15; L.b.pos = b.ps; L.b.build();
    } else L = makeShape(r, 15, g % 2 ? daily : varied);
    dealReal(L, r, 60); State s = fresh(L); dig(L, s, 70, r); const View v = screen(L, s, id); Muse muse(v, uint64_t(g)); const int left = L.b.n - 70;
    if (g >= N) { bad[2] += muse.site.plain; continue; }
    double mean = 0; for (auto& q : muse(32)) mean += q.b.n / 32.; bad[0] += !muse.site.plain; bad[1] += std::abs(mean - left) / N;
  }
  return bad;
}

// 随便摆几块牌：各有各的大小、位置、层数和错开的方式，有的还缺几张
static Level odd(Rng& r) {
  Builder b; const int deep = 4 + r.below(22);
  for (int k = 2 + r.below(4); k > 0; k--) {
    const int wide = 1 + r.below(4), high = 1 + r.below(5), x = 4 * r.below(8), y = 4 * r.below(14), from = 1 + r.below(deep), to = from + r.below(deep), way = r.below(4), full = 6 + r.below(5);
    for (int z = from; z <= to; z++) for (int i = 0; i < wide; i++) for (int j = 0; j < high; j++) if (const int off = way == 3 ? 4 * r.below(2) : 4 * (z % 2); r.below(10) < full) b.pair(x + TILE * i + (way == 1 ? 0 : off), y + TILE * j + (way == 0 ? 0 : off), z);
  }
  while (b.ps.size() > size_t(MAXN / 2) || b.ps.size() % 3) b.ps.pop_back();
  Level L; L.types = 15; L.b.pos = b.ps; L.b.build(); return L;
}
// 返回：编出来的几千种牌位里，有几种和画面对不上
static std::array<int, 2> sane() {
  std::array<int, 2> n{};
  for (int g = 0; g < 30; g++) {
    Rng r(uint64_t(g) + 900); Level L = odd(r); if (L.b.n < 60) continue;
    dealReal(L, r, 60); State s = fresh(L); look(L, s); std::vector<int> id; std::vector<Tower> mind;
    for (int part = 0; part < 3; part++) {
      const View v = screen(L, s, id); if (v.pos.empty()) break;
      Muse muse(v, uint64_t(g), 1, &mind); int used = 0; for (int t = 0; t < MAXT; t++) used += v.cleared[size_t(t)] + v.out[size_t(t)]; used += int(v.bar.size());
      for (auto& q : muse(16)) {
        bool ok = (q.b.n - (q.s.last >= 0) + used) % 3 == 0;
        for (size_t i = 0; i < v.pos.size(); i++) { bool up = false; for (int o : q.b.above[i]) up = up || !q.s.gone[size_t(o)]; ok = ok && up != bool(v.lit[i]); }
        n[0]++; n[1] += !ok;
      }
      dig(L, s, L.b.n / 4, r);
    }
  }
  return n;
}

// 返回：残局里说一定能过的有几局，其中照着走却没过的有几局
static std::pair<int, int> endings() {
  int sure = 0, lost = 0; const Policy p = Policy::sorted();
  for (int g = 0; g < 60; g++) {
    Rng r(uint64_t(g) + 5); Level L = makeShape(r, 15, daily); dealReal(L, r, 60); State s = fresh(L); s.moves = 3; s.shuffles = 9; Sim sim(L.b, p); sim.salt = r.next(); sim.load(s, std::vector<int8_t>(L.type.begin(), L.type.end())); int lack = 0;
    while (sim.d.left > 45) { std::pair<float, int> best{-1e30f, 0}; sim.scores([&](int i, float v) { best = std::max(best, {v, i}); }); if (best.first < -500) sim.rescue(lack); else sim.step(best.second); }
    Guess now{L.b, s, {}, {}}; State& z = now.s; for (int i = 0; i < L.b.n; i++) z.gone[size_t(i)] = !(sim.d.blk[i] || sim.d.where[i] >= 0), z.type[size_t(i)] = sim.d.type[i];
    z.moves = z.shuffles = z.undos = 0; z.bar.assign(sim.d.bar, sim.d.bar + sim.d.slot); for (int t = 0; t < MAXT; t++) z.out[size_t(t)] = sim.d.out[t];
    Budget bud; bud.rollouts = 3000; bool promised = false; auto empty = [&] { return std::count(z.gone.begin(), z.gone.end(), 0) == 0 && std::all_of(z.out.begin(), z.out.end(), [](int k) { return !k; }); };
    for (int step = 0; step < 200 && !empty(); step++) {
      bud.seed = uint64_t(g * 1000 + step); const auto c = search({now}, 15, p, nullptr, bud, true); if (c.empty()) break;
      if (!promised && c[0].win < 1) break;   // 没把握的不管
      promised = true; take(now, c[0].tile); if (int(z.bar.size()) >= CAP) break;
    }
    sure += promised; lost += promised && !empty();
  }
  return {sure, lost};
}

// 最笨的穷举：能不能过。left：还在的牌
static bool brute(const Guess& g, std::string left, std::vector<int> bar, std::map<std::string, bool>& memo) {
  if (left.find('1') == std::string::npos) return bar.empty();
  if (auto it = memo.find(left); it != memo.end()) return it->second;
  bool ok = false;
  for (size_t i = 0; i < left.size() && !ok; i++) if (left[i] == '1' && std::all_of(g.b.above[i].begin(), g.b.above[i].end(), [&](int o) { return left[size_t(o)] == '0'; })) {
    std::vector<int> next = bar; int n = int(next.size()); next.push_back(0); insertBar(next.data(), n, g.s.type[i]); next.resize(size_t(n)); left[i] = '0'; ok = n < CAP && brute(g, left, next, memo); left[i] = '1';
  }
  return memo[left] = ok;
}
// 返回：小残局里能过的有几局、过不了的有几局、结论不对或者路走不通的有几局
static std::array<int, 3> exact() {
  std::array<int, 3> n{}; Rng r(7);
  for (int k = 0; k < 400; k++) {
    Guess g; const int kinds = 5 + k % 4, wide = 2 + k % 3; std::vector<int> bag; for (int t = 0; t < kinds * 3; t++) bag.push_back(t % kinds);
    for (size_t i = bag.size(); i > 1; i--) std::swap(bag[i - 1], bag[size_t(r.below(int(i)))]);
    for (int i = 0; i < kinds * 3; i++) g.b.pos.push_back({12 * (i % wide) + 4 * r.below(3), 4 * r.below(2), -(i / wide)});
    g.b.build(); g.s.type = bag; g.s.gone.assign(bag.size(), 0); std::map<std::string, bool> memo; const bool can = brute(g, std::string(bag.size(), '1'), {}, memo);
    Ending end(g); int used = 0; const auto path = end.solve(200000, used); bool ok = path.empty() != can && end.whole >= path.empty(); n[can ? 0 : 1]++;
    Guess now = g; for (int i : path) ok = ok && bare(now, i) && (take(now, i), int(now.s.bar.size()) < CAP); if (can) ok = ok && now.s.bar.empty() && path.size() == bag.size();
    n[2] += !ok;
  }
  return n;
}

// 种数没忘掉的话，打分用的表只填了前 15 种，第 16 种读到的是没写过的内存
static int recalled() {
  Rng r(1); Level L = makeShape(r, 15, daily); deal(L, r); const size_t n = size_t(L.b.n); State s; s.gone.assign(n, 0); s.type.assign(n, UNKNOWN); s.mixed = true;
  for (int i = 0; i < L.b.n; i++) if (L.b.visible(i, s.gone) >= SEEN) s.type[size_t(i)] = L.type[size_t(i)];
  Law law; law.sure = true; law.few = 15; law.kinds[1] = 1; bool real; const std::vector<Guess> gs{{L.b, s, {}, {}}};
  const int before = kinds(gs, law, 1)[0].count(15); neat(gs, 15, 1, law, real); return (before != 16) + (kinds(gs, law, 1)[0].count(15) != 15);
}

int main(int argc, char** argv) {
  auto net = std::make_unique<Net>(); if (argc != 2 || !net->load(argv[1])) return fprintf(stderr, "读不出网络权重文件\n"), 2;
  const Policy p = Policy::tuned(); long deals = 0, badDeals = 0, rows = 0, badRows = 0;
  for (int g = 0; g < 100; g++) {
    Rng r(uint64_t(g) + 1); Level L = makeShape(r, 15, g % 3 ? daily : classic); deal(L, r); const Board& b = L.b; const size_t n = size_t(b.n);
    State s; s.gone.assign(n, 0); s.type.assign(n, UNKNOWN); s.moves = 2; s.shuffles = 1; s.undos = 1; for (int i = 0; i < b.n; i++) if (b.visible(i, s.gone) >= SEEN) s.type[size_t(i)] = L.type[size_t(i)];
    Sim sim(b, p); sim.salt = r.next(); sim.load(s, std::vector<int8_t>(L.type.begin(), L.type.end())); Eye eye(net.get(), b, 15), again(net.get(), b, 15); int lack = 0;
    while (!sim.done() && lack < 9) {
      const auto& d = sim.d;
      if (r.below(8) == 0) {   // 发牌
        Guess now{b, s, {}, {}}; State& z = now.s; for (int i = 0; i < b.n; i++) { const bool on = d.blk[i] || d.where[i] >= 0; z.gone[size_t(i)] = !on; z.type[size_t(i)] = !on || !d.blk[i] || d.vis[i] ? d.type[i] : UNKNOWN; }
        z.moves = d.moves; z.shuffles = d.shuffles; z.undos = d.undos; z.last = d.last; z.held = d.held; z.bar.assign(d.bar, d.bar + d.slot); for (int t = 0; t < MAXT; t++) z.out[size_t(t)] = d.out[t];
        Sim fast(now.b, p), slow(now.b, p); Dealer table(now, 15, fast); table.deal(fast, r); slow.load(z, std::vector<int8_t>(fast.d.type, fast.d.type + b.n)); deals++; badDeals += !equal(fast, slow, b.n);
      }
      std::vector<int> can; Eye::legal(sim, 15, [&](int i) { can.push_back(i); }); if (can.empty()) { sim.rescue(lack); continue; }
      const int pick = can[size_t(r.below(int(can.size())))]; eye.look(sim); Rows a; eye.after(sim, pick, a);
      // 只比能直接比的：没露出不认得的牌；压在下面的牌要么露出来了而且它底下没有牌，要么还被别的亮牌压着。
      // 别的情况下两者本来就不同：估分时还不知道露出来的是什么，也不去看它底下
      bool plain = d.held < 0; if (pick >= 0) for (int u : b.under[size_t(pick)]) { bool open = false; for (auto& o : b.over[size_t(u)]) open |= o.id != pick && d.where[o.id] >= 0; plain = plain && (d.blk[u] == 1 ? d.vis[u] && b.under[size_t(u)].empty() : open); }
      const Sim::Data before = d; sim.step(pick);
      for (int u = 0; u < b.n; u++) plain = plain && !(d.blk[u] && d.vis[u] && !before.vis[u]);
      if (!plain) continue;
      again.look(sim); std::vector<int> x, y; for (int k = 0; k < a.n; k++) if (a.id[k] < Net::TIP) x.push_back(a.id[k]);
      for (int k = 0; k < again.base.n; k++) if (again.base.id[k] < Net::TIP) y.push_back(again.base.id[k]);
      std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end()); rows++; badRows += x != y;
    }
  }
  const auto [wrong, bad] = piles(); const int side = column(), unsure = judged(), flips = turned(), stale = recalled(); const double right = foresee(); const auto [missed, off, taken] = pillars(); const auto [guesses, odds] = sane(); const auto [sure, lost] = endings(); const auto [easy, dead, mistaken] = exact();
  printf("发牌 %ld 次，不同 %ld；打分 %ld 次，不同 %ld；认错堆的 %d 张；小堆 32 种，猜错 %d；真机第二关认错堆的 %d 张；发牌规律看错的 %d 局；猜中快翻出来的牌 %.1f%%；翻转写错的 %d 种；种数没忘的 %d 处；柱子没认出的 %.0f 局，张数平均差 %.0f，误认的 %.0f 局；古怪牌位的 %d 种猜法，和画面对不上的 %d 种；残局说能过的 %d 局，没过的 %d 局；小残局能过的 %d 局、过不了的 %d 局，答错的 %d 局\n",
         deals, badDeals, rows, badRows, wrong, bad, side, unsure, 100 * right, flips, stale, missed, off, taken, guesses, odds, sure, lost, easy, dead, mistaken);
  return badDeals || badRows || deals < 500 || rows < 500 || wrong || bad || side || unsure > 6 || right < 0.09 || flips || stale || missed > 1 || off > 40 || taken || guesses < 800 || odds || sure < 20 || lost || easy < 50 || dead < 50 || mistaken;
}
