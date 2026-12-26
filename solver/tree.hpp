// 搜索：所有线程共用一棵树。
//
// 每次推演先随机发好看不见的牌，再从眼前的局面往下走：树里按“平均结果 + 探索”选，走到新局面就停，由网络（net.hpp）估一个分。
// 看不见的牌每次都不同，所以不会偷看到答案。局面按“拿走了哪几张牌”来认：先后不同、拿走的一样，就算同一个，存在一张大表里。
// 网络没练过的，改用快速策略打到底来估分：图案太少或牌太少的小关，还有图案照规律发的（网络是在完全随机的牌上练的，看不出同图案的三张多半挨着，会以为没救了）。
#pragma once
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <map>
#include <thread>
#include "ending.hpp"
#include "net.hpp"
#include "adaptive.hpp"
#include "coord.hpp"
#include "phase.hpp"
namespace sheep {

// 多个线程同时读写、不加锁的散列表
struct Table {
  struct Cell {
    std::atomic<uint64_t> id;    // 是哪个局面；0 = 空的
    std::atomic<int64_t> sum;    // 推演结果之和（定点小数）
    std::atomic<int32_t> n;      // 推演了几次
    std::atomic<float> v0, key;  // 网络估的分（加 1 以后的值，0 = 还没有）和差几个道具
    std::atomic<uint16_t> grown, said;  // grown：往下的几步已经打过分了；said：v0 和 key 是几次的平均
  };
  static constexpr double ONE = 4294967296.0; static constexpr auto lax = std::memory_order_relaxed;
  Cell* cells; size_t mask, most; int64_t room, last = 0; std::atomic<int64_t> used{0};
  static Cell* fresh(size_t cap) { auto* c = static_cast<Cell*>(std::calloc(cap, sizeof(Cell))); if (!c) throw std::bad_alloc(); return c; }
  Table(size_t want, size_t most) : most(most) {   // 一格 32 字节。平时一次搜索只用几千格，表小才都在缓存里；不够了再搬到大的
    size_t cap = 4096; while (cap < want && cap < most) cap <<= 1;
    cells = fresh(cap); mask = cap - 1; room = int64_t(cap / 4 * 3);
  }
  // 照刚才这一段用掉的格数，下一段会不会不够；不够就换一张大的。只能在没有别的线程用表的时候叫。返回换没换
  bool grow() {
    const int64_t now = used.load(lax), step = now - last; last = now; size_t cap = mask + 1; while (cap < most && now + 3 * step > int64_t(cap / 2)) cap <<= 1;
    if (cap == mask + 1) return false;
    Cell* to = fresh(cap); for (size_t i = 0; i <= mask; i++) if (const uint64_t h = cells[i].id.load(lax)) { size_t k = h & (cap - 1); while (to[k].id.load(lax)) k = (k + 1) & (cap - 1); std::memcpy(static_cast<void*>(&to[k]), static_cast<const void*>(&cells[i]), sizeof(Cell)); }
    std::free(cells); cells = to; mask = cap - 1; room = int64_t(cap / 4 * 3); return true;
  }
  ~Table() { std::free(cells); }
  Table(const Table&) = delete; Table& operator=(const Table&) = delete;
  void touch(uint64_t h) const { __builtin_prefetch(&cells[h & mask]); }
  Cell* find(uint64_t h) const { for (size_t k = h & mask;; k = (k + 1) & mask) { const uint64_t id = cells[k].id.load(lax); if (id == h) return &cells[k]; if (!id) return nullptr; } }
  Cell* make(uint64_t h) {   // 表快满时返回空
    for (size_t k = h & mask;; k = (k + 1) & mask) {
      uint64_t id = cells[k].id.load(lax); if (id == h) return &cells[k];
      if (id) continue;
      if (used.load(lax) >= room) return nullptr;
      if (cells[k].id.compare_exchange_strong(id, h, lax)) { used.fetch_add(1, lax); return &cells[k]; }
      if (id == h) return &cells[k];
    }
  }
};

// 第 i 张现在能不能点：没拿走，也没有别的牌压着。i < 0 是移出的牌，随时能点
inline bool bare(const Guess& g, int i) {
  if (i < 0) return true;
  const auto& up = g.b.above[size_t(i)];
  return !g.s.gone[size_t(i)] && (size_t(i) >= g.lit.size() || g.lit[size_t(i)]) && std::all_of(up.begin(), up.end(), [&](int k) { return g.s.gone[size_t(k)]; });
}

// 暗牌上面是不是都有牌压着。不是的话，这种牌位少编了东西，不能照它直接找答案
inline bool settled(const Guess& g) {
  for (size_t i = 0; i < g.lit.size(); i++) if (!g.lit[i] && !g.s.gone[i] && std::all_of(g.b.above[i].begin(), g.b.above[i].end(), [&](int k) { return g.s.gone[size_t(k)]; })) return false;
  return true;
}

inline double sigmoid(float x) { return 1 / (1 + std::exp(-double(x))); }

struct Tree {
  static constexpr uint64_t ROOT = 0x1234567890abcdefull; static constexpr auto lax = std::memory_order_relaxed;
  Table tb; Table::Cell* root; const Budget& bud; const std::vector<Candidate>& first;
  // 表满了就没法往深处想。实测每秒用掉一两百万格，想两秒多以内留 256MB 就够，更久再翻倍，最多 1GB
  // 一开始按第一段（10 毫秒，或者总时间的一成）最多能用掉多少来定：每个线程每毫秒不到 800 格（用网络时量到过 330）
  static size_t start(const Budget& bud) { const size_t all = size_t(bud.rollouts) * 24; return bud.millis ? std::min(all, size_t(std::max(10, bud.millis / 10)) * size_t(std::max(1, bud.threads)) * 800) : all; }
  std::array<double, 7> discount{};
  std::vector<Table::Cell*> heads;
  void bind() {
    root = tb.make(ROOT);
    heads.resize(first.size());
    for (size_t i = 0; i < first.size(); i++) heads[i] = tb.make(ROOT + sign(first[i].tile));
  }
  Tree(const Budget& bud, const std::vector<Candidate>& first) : tb(start(bud), size_t(1) << (bud.millis <= 2400 ? 23 : bud.millis <= 4800 ? 24 : 25)), root(nullptr), bud(bud), first(first) {
    bind();
    for (size_t i = 0; i < discount.size(); i++) discount[i] = std::pow(bud.lack, int(i));
  }
  void grow() { if (tb.grow()) bind(); }

  // 每一步的签名；拿走哪几张牌 = 签名之和，和先后无关
  static uint64_t sign(int act) { uint64_t h = (uint64_t(int64_t(act) + (1 << 24)) + 0x9E3779B97F4A7C15ull) * 0xff51afd7ed558ccdull; h ^= h >> 32; h *= 0xc4ceb9fe1a85ec53ull; return h ^ (h >> 29); }

  // 平均结果 + 探索：看着好的、先验高的、试得少的优先
  struct Selection {
    double mean, side, best = -1e30;
    int pick = -1;
    Selection(const Table::Cell* me, const Budget& bud) {
      const double seen = me->n.load(lax);
      mean = double(me->sum.load(lax)) / Table::ONE / std::max(1.0, seen);
      side = bud.explore * std::min(1.0, bud.calm * mean) * std::sqrt(seen + 1);
    }
    void offer(int k, const Table::Cell* c, double prior) {
      const double tried = c ? c->n.load(lax) : 0;
      const double v0 = c ? double(c->v0.load(lax)) - 1 : -1;
      const double q = tried > 0 ? double(c->sum.load(lax)) / Table::ONE / tried : v0 >= 0 ? v0 : mean;
      const double u = q + side * prior / (1 + tried);
      if (u > best) best = u, pick = k;
    }
  };
  // 根节点的各条边每次都要看，直接缓存它们的地址。表扩容后在 bind 里重新定位。
  int start(const std::vector<char>& can) const {
    Selection best(root, bud);
    for (size_t k = 0; k < first.size(); k++) if (can[k]) best.offer(int(k), heads[k], first[k].prior);
    return best.pick;
  }
  Table::Cell* child(int k) { return heads[size_t(k)]; }

  struct Trail { Table::Cell* at[1200]; int n = 0; };
  // 往下走的时候就先把次数加上：别的线程会觉得这条路刚试过、还没有好结果，自然去试别的
  static int enter(Trail& t, Table::Cell* c) { if (!c) return 1; if (t.n < 1200) t.at[t.n++] = c; return c->n.fetch_add(1, lax); }

  // 从不同的路走到同一个局面时，网络会按不同的发牌再估一次，记平均
  static void note(Table::Cell* c, float key, float v0) {
    const int n = c->said.load(lax); if (!n) { c->key.store(key, lax); c->v0.store(v0 + 1, lax); c->said.store(1, lax); return; }
    const float w = 1.f / float(std::min(n + 1, 64)), k0 = c->key.load(lax), v1 = c->v0.load(lax);
    c->key.store(k0 + w * (key - k0), lax); c->v0.store(v1 + w * (v0 + 1 - v1), lax); if (n < 64) c->said.store(uint16_t(n + 1), lax);
  }

  // 推演一次，第一步走 first 里的第 begin 种（它的格子已经记进 path 了）。返回 (价值, 不再缺道具的概率)
  // key[i] 是第 i 张牌的编号：不同猜法里同一位置的牌编号相同，结果就能合在一起算。eye 为空时用快速策略打到底
  std::pair<double, double> simulate(Sim& sim, const std::vector<int>& key, Eye* eye, int begin, Trail& path) {
    auto name = [&](int i) {
      if (i < 0) return sign(i);
      int a = key[size_t(i)];
      // 同一个新位置翻出不同图案时，点它的得分应分开。没点它的其它路线仍共享统计。
      if ((bud.adapt & INFO) && a >= MAXN) a += 1000000 * (1 + int(sim.d.type[i]));
      return sign(a);
    };
    int lack = 0, pick = first[size_t(begin)].tile; uint64_t h = ROOT + name(pick); Table::Cell* at = path.at[path.n - 1]; std::pair<float, int> a[MAXN + MAXT]; double rest = 1, sure = 1; bool only = false;
    const bool dry = (bud.adapt & RISK) != 0 || bud.afterItem;
    const int before = sim.d.left+sim.d.nout;
    auto guess = [&](const float* y) {
      sure = sigmoid(y[2]);
      rest = dry ? .70 * sigmoid(y[1]) + .30 * sure : sigmoid(y[1]);
    };
    // 纯胜负在难局前期常为全零。走死时胜率仍为零，价值里另记走了多远。
    auto blocked = [&] {
      sure = 0;
      rest = (eye ? .12 : .60) * double(before - sim.d.left - sim.d.nout) / std::max(1, before);
    };
    auto finish = [&](int i) {   // 到此为止，估计点完第 i 张以后还值多少
      if (eye) { float y[Net::OUT]; eye->look(sim); eye->value(sim, i, y); guess(y); return; }
      if (dry) {
        sim.dryStep(i);
        while (!sim.done()) {
          if(sim.openFinish())return;
          int next;
          if (!sim.best(next)) { blocked(); return; }
          sim.dryStep(next);
        }
        if (sim.d.slot) blocked();
        return;
      }
      sim.step(i);
      const int end = sim.playout(6, lack); rest = end > 6 ? 0 : discount[size_t(end - lack)]; sure = end == lack;
    };
    for (int depth = 1; depth < 1000; depth++) {
      if (!only && at->n.load(lax) == 1 && at->v0.load(lax) == 0) { finish(pick); goto done; }   // 第一次走、又没估过分的一步
      only = false;
      if(dry)sim.dryStep(pick);else sim.step(pick);
      int keep = 0;
      for (;;) {   // 到了一个新局面：挑出值得考虑的几步
        if (sim.done()) { if (dry && sim.d.slot) blocked(); goto done; }
        // 只有一张能凑齐三张时，不必给其余牌打分。撤回后暂时不能拿的那张不在 open 里。
        if (sim.d.slot >= 2) {
          const auto& d = sim.d; int hits = 0, move = 0;
          for (int k = 0; k < d.nopen && hits < 2; k++) if (d.cnt[int(d.type[d.open[k]])] == 2) hits++, move = d.open[k];
          if (d.nout) for (int t = 0; t < sim.kinds && hits < 2; t++) if (d.out[t] && d.cnt[t] == 2) hits++, move = -1 - t;
          if (hits == 1) { a[0] = {1000, move}; keep = 1; break; }
          if (!hits && d.slot >= CAP-1) { if (dry) { blocked(); goto done; } sim.rescue(lack); if (lack > 6) goto done; continue; }
        }
        int m = 0; float top = -1e30f; sim.scores([&](int i, float v) { a[m++] = {v, i}; top = std::max(top, v); });
        if (top < -500) { if (dry) { blocked(); goto done; } sim.rescue(lack); if (lack > 6) goto done; continue; }
        if (top > 500) { int n = 0; for (int k = 0; k < m; k++) if (a[k].first > 500) a[n++] = a[k]; m = n; }   // 能消就只考虑消除
        keep = std::min(m, bud.width); std::partial_sort(a, a + keep, a + m, [](auto& x, auto& y) { return x.first > y.first; }); break;
      }
      uint64_t id[64]; for (int k = 0; k < keep; k++) tb.touch(id[k] = h + name(a[k].second));
      if (keep == 1) {   // 只有一种走法：不停，接着往下
        pick = a[0].second; h = id[0]; at = tb.make(h); enter(path, at); if (!at) { finish(pick); goto done; }
        only = true; continue;
      }
      double pr[64], sum = 0; float ks[64], hi = -1e30f; const double worth = discount[size_t(lack)];
      if (at->grown.load(lax) == 0) {   // 这个局面第一次细看：给这几步打分，取最好的当它的分
        at->grown.store(1, lax); if (!eye) { finish(a[0].second); goto done; }
        float y[Net::OUT], best[Net::OUT] = {}; int b = -1; eye->look(sim);
        for (int k = 0; k < keep; k++) {
          eye->value(sim, a[k].second, y);
          if (b < 0 || y[1] > best[1]) b = k, std::memcpy(best, y, sizeof y);
          if (auto* c = tb.make(id[k])) note(c, y[0], float(sigmoid(y[1]) * worth));
        }
        enter(path, tb.find(id[b])); guess(best); goto done;
      }
      Table::Cell* child[64];
      bool looked = false;
      for (int k = 0; k < keep; k++) {
        auto* c = child[k] = tb.find(id[k]);
        if (eye && (bud.adapt & INFO) && !c && a[k].second >= 0 && key[size_t(a[k].second)] >= MAXN) {
          if (!looked) { eye->look(sim); looked = true; }
          float y[Net::OUT]; eye->value(sim,a[k].second,y);
          if ((c = child[k] = tb.make(id[k]))) note(c, y[0], float(sigmoid(y[1]) * worth));
        }
        ks[k] = eye && c && c->v0.load(lax) > 0 ? c->key.load(lax) : -1e30f; hi = std::max(hi, ks[k]);
      }
      for (int k = 0; k < keep; k++) { pr[k] = (a[k].first - a[0].first) / bud.heat; if (hi > -1e29f) pr[k] += ks[k] < -1e29f ? -0.3 / bud.own : (ks[k] - hi) / bud.own; sum += pr[k] = std::exp(pr[k]); }
      Selection best(at, bud);
      for (int k = 0; k < keep; k++) best.offer(k, child[k], pr[k] / sum);
      const int b = best.pick; pick = a[b].second; h = id[b]; at = child[b] ? child[b] : tb.make(h); enter(path, at); if (!at) { finish(pick); goto done; }   // 表满了：到此为止
    }
  done:
    const double v = lack > 6 ? 0.0 : discount[size_t(lack)] * rest; const int64_t add = int64_t(v * Table::ONE);
    for (int k = 0; k < path.n; k++) path.at[k]->sum.fetch_add(add, lax);
    return {v, lack ? 0.0 : sure};
  }
};

// 网络练的是 15 种图案、两百来张牌的大关。差得太远的关卡它没见过，不用
inline bool suits(const std::vector<Guess>& gs, int types) {
  if (types < 12) return false;
  size_t all = 0; for (auto& g : gs) { all += size_t(g.b.n); for (int k : g.s.used) all += size_t(k); }
  return all >= 120 * gs.size();
}

// 牌全都看得见时，照快速策略一路走，不用道具能不能走完。能的话返回要点的牌，不能返回空
inline std::vector<int> smooth(const Guess& g, const Policy& p) {
  State s = g.s; s.moves = s.shuffles = s.undos = 0; Sim sim(g.b, p); sim.load(s, std::vector<int8_t>(s.type.begin(), s.type.end())); std::vector<int> path;
  while (!sim.done()) { int pick; if (!sim.best(pick)) return {}; path.push_back(pick); sim.step(pick); }
  return sim.d.slot ? std::vector<int>{} : path;
}
struct Road { std::vector<int> path; bool lost = false, observe = false; };   // 残局里找到的整条路，依次是要点的牌，NONE = 移出；lost：找过了，没找到

// gs 是几种可能的牌位，眼前的牌都排在最前面、顺序一致。推演时轮流用，这样选出来的一步不会只适合其中一种。
// 只有一种走法时不用想；rate = true 表示仍然要推演，因为想知道它值多少。价值不到 poor 的，不多想，反正要换一种想法重来
inline std::vector<Candidate> search(const std::vector<Guess>& gs, int types, const Policy& p, const Net* net, const Budget& bud, bool rate = false, double poor = 0, Road* road = nullptr, std::vector<Dealer>* reuse = nullptr) {
  // clear：什么都看得见了。这时只要有一次推演走通了，就证明这么走一定能过，不用再比，照着走就行（穷举没找到、推演却碰上了，很少见）
  const bool clear = std::all_of(gs.begin(), gs.end(), [](const Guess& g) { return std::none_of(g.s.type.begin(), g.s.type.end(), [](int t) { return t == UNKNOWN; }); });
  std::map<int, float> prior; std::vector<Candidate> c; const size_t many = gs.size(); if (net && (clear || bud.neat > bud.ruled || !suits(gs, types))) net = nullptr;
  for (auto& g : gs) for (auto& x : candidates(g, types, p, bud)) prior[x.tile] += x.prior / float(many);
  for (auto& [tile, v] : prior) c.push_back({tile, v});
  if (c.empty() || bud.rollouts <= 0) return c;
  if (!clear && many == 1 && !gs[0].uncertain && settled(gs[0])) {
    HiddenEnding proof;
    if (proof.solve(gs[0], bud.ending, true) && proof.first != Ending::NONE) {
      const int step = proof.first;
      const auto it = std::find_if(c.begin(), c.end(), [step](auto& x) { return x.tile == step; });
      if (it != c.end()) c.erase(it);
      c.insert(c.begin(), Candidate{step, 1, 1, 1, 1, 0});
      if (road) road->observe = true;
      return c;
    }
  }
  if (clear && settled(gs[0])) {   // 残局有确定的答案，先直接找：照快速策略走一遍，不行再穷举；都找不到，才接着往下推演
    // 只剩移出牌时，可能漏认了其中一张，无法再往牌堆深处补牌。缺牌时保留可点候选，不报必胜。
    const State& s = gs[0].s;
    std::array<int, MAXT> count = s.out;
    for (int t : s.bar) count[size_t(t)]++;
    for (size_t i = 0; i < s.type.size(); i++) if (!s.gone[i]) count[size_t(s.type[i])]++;
    if (std::any_of(count.begin(), count.end(), [](int n) { return n % 3 != 0; })) return c;
    Ending end(gs[0]); int used = 0; auto path = smooth(gs[0], p); if (path.empty()) path = end.solve(bud.ending, used); if (road) *road = {path, path.empty()};
    if (const int go = path.empty() ? Ending::NONE : path[0]; go != Ending::NONE) {
      auto at = std::find_if(c.begin(), c.end(), [&](const Candidate& x) { return x.tile == go; }); Candidate best = at == c.end() ? Candidate{go, 1} : *at; if (at != c.end()) c.erase(at);
      best.routeMoves = used; best.win = used == 0; best.value = 1 - 0.02 * used; best.runs = 1; c.insert(c.begin(), best); return c;
    }
    if (poor > 0 && end.fits && end.whole) { c[0].runs = 1; return c; }   // 不用道具真的过不了
  }
  if (c.size() == 1 && !rate) return c;
  // 连点时只拿走已知图案。牌位、已见过的图案、补全暗牌的条件没变，只更新槽和遮挡。
  // reuse 只在同一批 gs 上用；换截图、洗牌、撤回、移出时另建，避免把错的假设带到下一帧。
  std::vector<Dealer> local;
  auto& table = reuse ? *reuse : local;
  if (table.empty()) {
    table.reserve(many);
    for (auto& g : gs) { Sim sim(g.b, p); table.emplace_back(g, types, sim); }
    const int copies = std::clamp(std::min(bud.rollouts / int(many) / 3, bud.millis ? bud.millis / 2 : 48), 4, 48);
    const Spacing cluster(gs, bud);
    share(bud.threads, int(many), [&](int w) {
      Rng r(bud.seed * 7907ull + uint64_t(w) + 5);
      auto& d=table[size_t(w)];
      if ((bud.adapt & BELIEF) && bud.phase>.15) {
        const auto seen=Dealer::seenIn(d.g,d.kinds);
        Change shift(seen);
        if (shift.allocate(d,r)) {
          d.study(copies,shift.concentration(seen,r,float(bud.neat)*.78f),false,r);
          return;
        }
      }
      cluster.sample(d,copies,bud,r);
    });
  } else {
    for (auto& d : table) { Sim sim(d.g.b, p); d.refresh(sim); }
  }
  if (net) {   // 第一步的先验听网络的
    std::vector<float> sum(c.size(), 0.f); std::vector<int> times(c.size(), 0);
    for (size_t w = 0; w < many; w++) { Rng r(bud.seed + 11); Sim sim(gs[w].b, p); table[w].deal(sim, r); Eye eye(net, gs[w].b, gs[w].count(types)); eye.look(sim); float y[Net::OUT]; for (size_t k = 0; k < c.size(); k++) if (bare(gs[w], c[k].tile)) eye.value(sim, c[k].tile, y), sum[k] += y[0], times[k]++; }
    for (size_t k = 0; k < c.size(); k++) sum[k] /= float(std::max(1, times[k]));
    const float top = *std::max_element(sum.begin(), sum.end()); double all = 0;
    for (size_t k = 0; k < c.size(); k++) all += c[k].prior = float(std::exp((sum[k] - top) / bud.lin));
    for (auto& x : c) x.prior /= float(all);
  }
  if (!clear && (bud.adapt & (RISK | INFO))) probe(c, table, p, bud);
  std::stable_sort(c.begin(), c.end(), [](auto& x, auto& y) { return x.prior > y.prior; }); if (int(c.size()) > bud.width) c.resize(size_t(bud.width));

  // 连着点的时候，有的牌在一些猜法里亮了，在另一些里还被猜出来的牌压着：只在点得了的猜法里推演它
  std::vector<std::vector<char>> can(many); for (size_t w = 0; w < many; w++) for (auto& x : c) can[w].push_back(bare(gs[w], x.tile));
  // 眼前的牌在每种猜法里编号一样；猜出来的牌按位置编号
  std::vector<std::vector<int>> key(many); std::map<std::array<int, 3>, int> where;
  for (size_t w = 0; w < many; w++) {
    const size_t known = many > 1 ? gs[w].lit.size() : MAXN;
    for (size_t i = 0; i < gs[w].b.pos.size(); i++) { auto& q = gs[w].b.pos[i]; key[w].push_back(i < known ? int(i) : where.try_emplace({q.x, q.y, q.z}, MAXN + int(where.size())).first->second); }
  }

  Tree tree(bud, c); std::atomic<int> next{0}, proof{-1}; const int nt = std::max(1, bud.threads); double until = 0, limit = bud.millis; int cap = bud.rollouts;
  using Clock = std::chrono::steady_clock; const auto begin = Clock::now(); auto ms = [&] { return std::chrono::duration<double, std::milli>(Clock::now() - begin).count(); };
  std::vector<std::vector<double>> wins(size_t(nt), std::vector<double>(c.size(), 0.0));
  struct Desk { std::vector<std::unique_ptr<Sim>> sims; std::vector<std::unique_ptr<Eye>> eyes; Tree::Trail path; };   // 每个线程一套
  // 第 j 次试每条根边时使用同一套牌位和随机数。仅在可行动作集合一致时配对，
  // 避免把在甲布局上能点、在乙布局上被压住的牌派到乙上。
  std::atomic<int> draws[64]{};
  const bool paired = (bud.adapt & RISK) && c.size() <= 64 &&
      std::all_of(can.begin(), can.end(), [](const auto& q) { return std::find(q.begin(), q.end(), 0) == q.end(); });
  std::vector<std::unique_ptr<Desk>> desks(static_cast<size_t>(nt));
  auto once = [&](int id, int k) {   // 推演第 k 次
    auto& d = desks[size_t(id)]; if (!d) { d = std::make_unique<Desk>(); for (auto& g : gs) d->sims.emplace_back(new Sim(g.b, p)), d->eyes.emplace_back(net ? new Eye(net, g.b, g.count(types)) : nullptr); }
    const int a = tree.start(can[size_t(k) % many]); if (a < 0) return;
    if (paired) k = draws[a].fetch_add(1, std::memory_order_relaxed);
    const size_t w = size_t(k) % many;
    d->path.n = 0; Tree::enter(d->path, tree.root); Tree::enter(d->path, tree.child(a)); Rng r(bud.seed * 1000003ull + uint64_t(k)); Sim& sim = *d->sims[w]; table[w].deal(sim, r); sim.salt = r.next();
    const double sure = tree.simulate(sim, key[w], d->eyes[w].get(), a, d->path).second; wins[size_t(id)][size_t(a)] += sure;
    if (clear && sure == 1 && sim.d.shuffles == gs[w].s.shuffles) proof = a;
  };
  auto work = [&](int id) { for (int k; proof < 0 && (k = next++) < cap;) { if (bud.millis && k % 8 == 0 && ms() > until) return; once(id, k); } };
  // 分段想：领先的一步就算后面的时间全给第二名也追不上，就提前结束
  // 短时实战另做一次检查。只有发牌规律明确、领先明显且大量推演几乎都能走通才早停。
  // 这只是节省时间，不把统计估计当作必胜。纯次数模式、道具比较和困难局仍按原预算。
  const bool early = bud.routine && !rate && !clear && bud.millis >= 16 && bud.millis <= 250;
  for (bool more = true; more;) {
    const double slice = early && !next.load() ? std::max(4., bud.millis / 4.) : std::max(10., bud.millis / 10.);
    until = bud.millis ? std::min(limit, ms() + slice) : 0;
    team(nt, work);
    int top = 0, second = 0, all = 0; double best = 0;
    for (size_t k = 0; k < c.size(); k++) if (auto* q = tree.child(int(k)); q && q->n.load() > 0) {
      auto& x = c[k]; x.runs = q->n.load(); x.value = double(q->sum.load()) / Table::ONE / x.runs; x.win = 0; for (auto& v : wins) x.win += v[k] / x.runs;
      all += x.runs; if (x.runs > top) second = top, top = x.runs, best = x.value; else second = std::max(second, x.runs);
    }
    const double times = best < poor ? 1 : 1 + (bud.hard - 1) * std::clamp((bud.safe - best) / 0.4, 0., 1.); limit = bud.millis * times;
    if (proof >= 0 || (early && all >= 512 && top >= 192 && top > 1.5 * second && best >= 0.99)) more = false;
    else if (bud.millis) {
      const double elapsed = std::max(0.001, ms());
      more = elapsed < limit - (early ? 1 : 5) && next < cap && top - second < all * (limit - elapsed) / elapsed;
    }
    else more = next < bud.rollouts * times - 1 && top - second < bud.rollouts * times - next, cap = int(std::min(bud.rollouts * times, double(next + bud.rollouts)));
    if (more) tree.grow();  // 最后一轮不用把整张表搬到新地址
  }
  if (proof >= 0) c[size_t(proof)].win = c[size_t(proof)].value = 1;
  const int sure = proof < 0 ? 0 : c[size_t(proof)].tile; std::stable_sort(c.begin(), c.end(), [&](auto& x, auto& y) { return proof >= 0 && (x.tile == sure) != (y.tile == sure) ? x.tile == sure : x.runs > y.runs; });
  return c;
}

// 眼前的第 i 张是什么图案；i < 0 是移出的 -1-i
inline int kindOf(const State& s, int i) { return i < 0 ? -1 - i : s.type[size_t(i)]; }

// 在编出来的牌位上点一张眼前的牌。返回是不是翻出了没见过的牌
inline bool take(Guess& g, int i) {
  State& s = g.s; const int t = kindOf(s, i); bool fresh = false;
  if (i < 0) s.out[size_t(t)]--;
  else {
    const Pos& at = g.b.pos[size_t(i)]; std::vector<int> hid;   // 它盖着的、还认不出图案的牌；中间隔着别的牌的也算，那张牌可能只挡住一角
    for (int j = 0; j < g.b.n; j++) if (s.type[size_t(j)] == UNKNOWN && !s.gone[size_t(j)] && g.b.pos[size_t(j)].z < at.z && Board::overlap(at, g.b.pos[size_t(j)]) && g.b.visible(j, s.gone) < SEEN) hid.push_back(j);
    s.gone[size_t(i)] = 1; for (int j : hid) fresh = fresh || g.b.visible(j, s.gone) >= SEEN;
    for (int j : g.b.under[size_t(i)]) if (size_t(j) < g.lit.size()) g.lit[size_t(j)] = std::all_of(g.b.above[size_t(j)].begin(), g.b.above[size_t(j)].end(), [&](int k) { return s.gone[size_t(k)]; });
  }
  int n = int(s.bar.size()); s.bar.push_back(0); s.last = insertBar(s.bar.data(), n, t) || i < 0 ? -1 : i; s.held = -1; s.bar.resize(size_t(n));
  return fresh;
}

// 这一局有多像照规律发的：1 = 像，0 = 完全随机，或者洗过牌。real：是不是真机的那种规律。
// 看每张见过的牌平均提供多少证据（Seen::real），取最说得通的那种牌位。用猜的牌位量过：真机的规律开局时一半在 0.65 以上，拿走 40 张以后几乎都在 0.45 以上；别的规律九成五在 0.2 以下，最高 0.43。
// 所以 0.45 以上就断定了（law，下一步传回来）：规律中途不会变，之后哪怕有一步猜错了层数、显得不像，也不推翻。0.2 到 0.45 之间先当作是。
// 不是的话，再看是不是只是三张隔得近：照那样发的九成五在 0.75 以下，完全随机的九成五在 0.75 以上，见过一百多张以后就完全分得开了。猜错了层数就会显得乱，所以也取最像的那种
// 不知道牌位的话，开局几乎看不出是不是真机的规律，拿走二十来张才看得出；这时只要三张隔得近，就先当作是：见过的真实牌局都是。
inline double neat(const std::vector<Guess>& gs, int types, uint64_t seed, Law& law, bool& real) {
  law.few = 0; if (gs[0].s.mixed) return law.sure = real = false, 0;
  struct Look { Dealer::Seen seen; Dealer::Seen::Fit fit; std::vector<int> size; double sum = -1e9; }; std::vector<Look> all; double like = -1e9; float low = 9;
  for (auto& g : gs) { auto& q = all.emplace_back(); q.seen = Dealer::seenIn(g, types); if (q.seen.kind.empty()) continue; q.size = Dealer::sizes(g); q.sum = double(q.seen.real(q.size, types, &q.fit)); like = std::max(like, q.sum / double(q.seen.kind.size())); }
  // 见过一百六十张以上还这么不像，说明当初断定错了：改口。真机规律的局那时都在 0.44 以上；别的规律误判的，那时几乎都在 0.2 以下
  if (law.sure && all[0].seen.kind.size() >= 160 && like < 0.25) law = {};
  law.sure = law.sure || like > 0.45; real = law.sure || like > 0.2;
  if (law.sure) {   // 反推一共有几组：照每种牌位都算一遍，越说得通的越算数
    // 有几种图案也说不准：没露过面的那几种，也许根本没有；也许还有一种没见过。每种可能的种数各算一遍，按有多像合起来。
    // 见过的真实关卡都是 14、15 种。没露过面的可以是随便哪几种，所以种数多的，说法也多（lgamma 那两项）
    int most = 3; for (int t = 0; t < MAXT; t++) if (gs[0].s.used[size_t(t)]) most = std::max(most, t + 1);
    for (int t : gs[0].s.type) most = std::max(most, t + 1);
    struct Way { double like; int kinds; Dealer::Tally t; }; std::vector<Way> ways; double first = -1e9, top = -1e9, sum = 0; for (auto& q : all) first = std::max(first, q.sum);
    const int few = std::max(most, types - 6), many = std::min({types + 1, MAXT, few + 7});
    for (size_t w = 0; w < gs.size(); w++) if (auto& q = all[w]; !q.size.empty() && q.sum > first - 7) for (int n = few; n <= many; n++) {
      // 同一组三张的图案高度相关。比较种数时只给一组一份证据，别把下层还没露面
      // 的种类过早排除。每种牌位自身的可信度 q.sum 和种数先验仍各计一次。
      Dealer::Seen::Fit fit; const bool same = n == types;
      const double adjustment = (same ? 0. : double(q.seen.real(q.size, n, &fit)) - q.sum)
          - double(q.seen.kind.size()) * std::log(double(n) / types)
          + std::lgamma(n + 1.) - std::lgamma(n - most + 1.);
      const double like = q.sum + adjustment / 3 - (same ? 0 : 1.8 + 0.7 * std::abs(n - types));
      top = std::max(top, like); ways.push_back({like, n, Dealer::tally(gs[w], q.size, n, same ? q.fit : fit)});
    }
    Dealer::Tally s; law.kinds.fill(0); for (auto& q : ways) if (q.like > top - 7) { const double x = std::exp(q.like - top); law.kinds[size_t(q.kinds - few)] += x; sum += x; s.sum += x * q.t.sum; s.mean += x * q.t.mean; s.square += x * q.t.square; s.blank += x * q.t.blank; }
    if (sum > 0) { law.few = few; for (auto& x : law.kinds) x /= sum; }
    if (s.sum > 1e-6 && s.sum > 2 * s.blank) law.groups = s.mean / s.sum, law.slack = std::sqrt(std::max(0.5, s.square / s.sum - law.groups * law.groups));
    else if (law.groups > 0) law.vague = true, law.slack = std::min(40.0, 1.2 * law.slack + 0.3);   // 看不出来：旧的数还用着，但越来越不当真
  }
  if (real) return 1;
  Rng r(seed); for (auto& q : all) low = std::min(low, Dealer::mess(q.seen, r));
  const double tidy = std::clamp((0.85 - double(low)) / 0.16, 0., 1.); real = tidy > 0.5 && gs[0].past.size() < 20; return real ? 1 : tidy;
}
// 每一副各抽一个图案种数，发牌时就照它发
inline std::vector<Guess> kinds(std::vector<Guess> gs, const Law& law, uint64_t seed) { Rng r(seed + 5); for (auto& g : gs) g.kinds = law.draw(r); return gs; }
// 编一批牌位，顺便看清发牌的规律（tidy、real 见 neat）。刚反推出总数，或者改了主意，就照新的重新编一批
template <class Many> std::vector<Guess> imagine(const Many& many, int types, uint64_t seed, Law& law, double& tidy, bool& real) {
  law.nominal = types;
  const Law was = law; auto gs = many(law); tidy = neat(gs, types, seed, law, real);
  // 牌位是照旧的总数撑大或削小过的，旧数要是错了，照它编的牌位就老是“看不出来”，会一直错下去：另编一批不管总数的，重新量一次
  if (law.vague) { Law open; open.sure = law.sure; open.nominal = types; const auto free = many(open); bool q; neat(free, types, seed, open, q); if (open.groups > 0) law = open; law.vague = false; }
  if (law.groups > 0 && std::abs(law.groups - was.groups) > 0.5 * std::max(1.0, std::min(was.slack, law.slack))) gs = many(law);
  return kinds(std::move(gs), law, seed);
}
// 快速策略用哪一套权重
inline Policy policyFor(const Budget& bud) { return bud.neat > bud.ruled ? Policy::sorted() : Policy::tuned(); }

// 想好第一张以后，再往下多想几张，凑成一串可以连着点的牌。沿用同一屏的牌位和暗牌样本，每加一张就更新一次槽和遮挡，重新搜索。
// 前面几张会翻出没见过的牌时，就该停下来看清了再想；只有推演里遥遥领先的（sure）才不看就接着点，看清了也多半不会改；不太稳的时候（safe）一定停下来看；槽里牌多的时候（brim），还得是正好能消除的。
// 刚凑齐的三张消失之前还占着地方：再点会挤满，或者再点就是同图案的第四张，都得等它们消失。反正要等，不如到此为止，趁这时候再看一眼。
// 到此为止之前还能再塞一张：把凑齐的那一下挪到最后，别的先点。结果一样，槽里最多 6 张时点下去的正好是第三张，不会输。
// road：牌全看得见时已经找到的整条路，照着走就行，不用再想
inline std::vector<int> ahead(std::vector<Guess>& gs, std::vector<Dealer>& table, const Candidate& choice, int types, const Policy& p, const Net* net, Budget bud, const Road& road) {
  const int first = choice.tile;
  if (bud.most <= 1 || road.observe) return {first};
  const auto initial = gs[0].s.bar; const auto lit = gs[0].lit;
  const bool blind = gs[0].blind;
  const State& now = gs[0].s; const int held = now.held;
  bool fresh = false;
  std::vector<int> line{first}, gone; const uint64_t seed = bud.seed; bud.rollouts = int(bud.rollouts * bud.again); bud.millis = int(bud.millis * bud.again);   // gone：这一串里凑齐了哪些图案
  auto has = [](const std::vector<int>& v, int t) { return std::find(v.begin(), v.end(), t) != v.end(); };
  const int hard = bud.hard; if (road.lost) bud.ending = 0;
  for (std::vector<int> bar = initial; int(line.size()) < bud.most;) {
    const int last = kindOf(now, line.back()); int n = int(bar.size()); bar.push_back(0); if (insertBar(bar.data(), n, last)) gone.push_back(last);
    bar.resize(size_t(n)); const bool wait = !gone.empty() && n + 3 * int(gone.size()) >= CAP - 1;
    if (wait && int(initial.size() + line.size()) >= CAP) break;
    if (wait && std::none_of(line.begin(), line.end(), [&](int i) { return std::count(initial.begin(), initial.end(), kindOf(now, i)) == 2; })) break;
    for (auto& g : gs) fresh = take(g, line.back()) || fresh;
    if ((bud.adapt & INFO) && fresh && road.path.empty() && ((n >= 4 && bud.neat<.75 && !bud.routine) || gs[0].b.n <= 48)) break;
    // 布局没摸清时，不把刚才还是暗的牌排进连点。翻出新牌且胜算偏低，等看到图案再想。
    if (blind && fresh && bud.neat <= 0.5 && bud.hard > 1 && choice.runs && choice.value < bud.safe) break;
    const State& s = gs[0].s; auto pair = [&](int t) { return std::count(bar.begin(), bar.end(), t) == 2; };
    auto open = [&](int i) { if (blind && i >= 0 && (size_t(i) >= lit.size() || !lit[size_t(i)])) return false; return std::all_of(gs.begin(), gs.end(), [&](const Guess& g) { return bare(g, i); }); };   // 不管哪种牌位，都已经亮了
    const bool full = fresh && n >= bud.brim;
    if (full) {
      bool any = false; for (int t = 0; t < types; t++) any = any || (s.out[size_t(t)] && pair(t));
      for (size_t i = 0; i < gs[0].lit.size(); i++) any = any || (!s.gone[i] && s.type[i] != UNKNOWN && pair(s.type[i]) && open(int(i)));
      if (!any) break;
    }
    bud.hard = fresh ? 1 : hard; bud.seed = seed + 15485863 * line.size(); std::vector<Candidate> c;
    if (road.path.size() > line.size()) { if (road.path[line.size()] == Ending::NONE) break; c.push_back({road.path[line.size()], 1}); } else c = search(gs, types, p, net, bud, false, 0, nullptr, &table);
    int runs = 0; for (auto& x : c) runs += x.runs;
    if (c.empty() || !open(c[0].tile) || has(gone, kindOf(s, c[0].tile)) || (full && !pair(kindOf(s, c[0].tile))) || (fresh && (c[0].runs < (bud.neat > 0.5 ? bud.easy : bud.sure) * runs || (hard > 1 && c[0].runs && c[0].value < bud.safe)))) break;
    if (wait) {
      for (size_t j = 0; j < line.size(); j++) {
        if (std::count(initial.begin(), initial.end(), kindOf(now, line[j])) != 2) continue;   // 另外两张得已经在槽里：别的哪一下没点上，都不影响它凑齐
        std::vector<int> order = line; order.erase(order.begin() + long(j)); order.push_back(c[0].tile); order.push_back(line[j]);
        // 只有后面的牌可能因这张牌延迟拿走而被挡住。每一种猜法都要通过检查。
        const int delayed = line[j]; bool good = held < 0 || order[0] != held;
        for (size_t k = j; good && delayed >= 0 && k+1 < order.size(); k++) if (order[k] >= 0) {
          for (auto& g : gs) {
            const auto up = g.b.above[size_t(order[k])];
            if (std::find(up.begin(), up.end(), delayed) != up.end()) { good = false; break; }
          }
        }
        if (good) return order;
      }
      break;
    }
    line.push_back(c[0].tile);
  }
  return line;
}

enum Item { MOVE, SHUFFLE, UNDO, ITEMS };  // 移出（含复活）、洗牌、撤回

inline bool usable(const State& s, int item) { return item == MOVE ? s.moves > 0 : item == SHUFFLE ? s.shuffles > 0 : s.undos > 0 && s.last >= 0; }

// 用掉“移出”或“撤回”以后的局面
inline Guess after(Guess g, int item) {
  State& s = g.s;
  if (item == MOVE) { s.moves--; const size_t few = std::min<size_t>(3, s.bar.size()); for (size_t k = 0; k < few; k++) s.out[size_t(s.bar[k])]++; s.bar.erase(s.bar.begin(), s.bar.begin() + long(few)); }
  else if (s.last < 0) { s.undos--; return g; }   // 这一副猜法里撤不回来
  else { s.undos--; s.gone[size_t(s.last)] = 0; s.held = s.last; s.bar.erase(std::find(s.bar.rbegin(), s.bar.rend(), s.type[size_t(s.last)]).base() - 1); }
  s.last = -1; return g;
}

// 复活是先点第七张，再移出最左三张。同图案会插队，与先移出再点的结果可能不同。
// 已知残局按实际顺序验证，优先试原建议。所有牌合计最多用一份残局搜索预算。
inline int revivePick(const Guess& g, int fallback, const Policy& p, long budget) {
  const State& s = g.s;
  const bool hidden = std::find(s.type.begin(), s.type.end(), UNKNOWN) != s.type.end();
  if (s.bar.size() != CAP - 1 || s.moves <= 0 || !settled(g) || (hidden && g.uncertain)) return fallback;
  std::vector<int> picks;
  for (int i = 0; i < g.b.n; i++) if (s.type[i] != UNKNOWN && bare(g, i) && i != s.held) picks.push_back(i);
  for (int t = 0; t < MAXT; t++) if (s.out[size_t(t)]) picks.push_back(-1 - t);
  if (auto at = std::find(picks.begin(), picks.end(), fallback); at != picks.end()) std::iter_swap(at, picks.begin());
  for (size_t k = 0; k < picks.size(); k++) {
    Guess next = g; take(next, picks[k]);
    if (next.s.bar.size() != CAP) continue;
    next = after(std::move(next), MOVE);
    next.s.moves = next.s.undos = next.s.shuffles = 0;
    if (hidden) {
      HiddenEnding end;
      if (end.solve(next, budget / long(picks.size() - k), false)) return picks[k];
      budget -= end.looked;
      continue;
    }
    if (!smooth(next, p).empty()) return picks[k];
    int used = 0; Ending end(next);
    if (!end.solve(budget / long(picks.size() - k), used).empty()) return picks[k];
    budget = std::max(0L, budget - end.looked);
  }
  return fallback;
}

// 只有一种道具时不必比较道具，但复活前仍须选择第七张。next 仅供点满槽时使用。
inline std::array<double, ITEMS> rescueAdvice(const std::vector<Guess>& gs, int types, const Policy& p, const Net* net, Budget bud, int* next = nullptr) {
  std::array<double, ITEMS> value{-1, -1, -1}; int kinds = 0; for (int item = 0; item < ITEMS; item++) kinds += usable(gs[0].s, item);
  if (kinds <= 1 && !(next && usable(gs[0].s, MOVE))) bud.rollouts = 0;
  auto broke = [](State& s) { s.moves = s.shuffles = s.undos = 0; };
  for (int item : {MOVE, UNDO}) if (usable(gs[0].s, item)) {
    std::vector<Guess> then; for (auto& g : gs) then.push_back(after(g, item)), broke(then.back().s);
    auto c = search(then, types, p, net, bud, true); if (!c.empty()) value[size_t(item)] = c[0].value;
    if (item == MOVE && next) {
      for (auto& x : c) if (x.tile >= 0 || gs[0].s.out[size_t(-1 - x.tile)] > 0) { *next = x.tile; break; }
      *next = revivePick(gs[0], *next, p, bud.ending);
    }
  }
  if (!usable(gs[0].s, SHUFFLE)) return value;
  // 洗完是什么图案谁也不知道：随机洗几种出来，每种都搜一遍，取平均
  const int K = 12; Budget part = bud; part.rollouts = bud.rollouts / K; part.millis = bud.millis ? std::max(1, bud.millis / K) : 0; part.ending = bud.ending / K; double sum = 0; Rng r(bud.seed + 77);
  for (int k = 0; k < K; k++) {
    std::vector<Guess> one{gs[size_t(k) % gs.size()]}; Guess& g = one[0]; State& s = g.s; Sim sim(g.b, p); Dealer(g, types, sim).deal(sim, r);
    std::vector<int> id; for (int i = 0; i < g.b.n; i++) if (!s.gone[size_t(i)]) id.push_back(i);
    for (size_t j = id.size(); j > 1; j--) std::swap(sim.d.type[id[j - 1]], sim.d.type[id[size_t(r.below(int(j)))]]);
    for (int i : id) s.type[size_t(i)] = g.b.visible(i, s.gone) >= SEEN || s.type[size_t(i)] != UNKNOWN ? sim.d.type[i] : UNKNOWN;
    broke(s); s.held = -1; s.mixed = true; part.seed = bud.seed + uint64_t(k); auto c = search(one, types, p, net, part, true); if (!c.empty()) sum += c[0].value;
  }
  value[SHUFFLE] = sum / K; return value;
}

// 一次完整的决定。many(law)：编一批可能的牌位；law：以前断定过什么，见 neat
struct Plan {
  std::vector<Candidate> c; std::vector<int> line;                           // 候选的几步，最好的在最前；从它开始可以连着点的几张
  std::array<double, ITEMS> item{-1, -1, -1}; int next = 99999;              // 不用道具就走不下去时（c 是空的），见 rescueAdvice
  double left = 0, neat = 0; bool real = false, save = false;                // 牌堆里大约还剩几张；其余见 neat 和下面
};
// 省着用道具（save）：平时当作手里一个也没有来想，走不下去了才拿出来比较用哪个。照规律发的牌多半不用道具就能过，不省的话，搜索会觉得道具不用白不用，明明还有解也去用。
// 可是局面已经很难、多半得靠道具的时候，“不用道具就能过”的机会最大的一步，未必是“用上道具能过”的机会最大的一步，那就把手里的都算进去重新想。
// 不是照规律发的，本来就得靠道具，也都算进去，不然过关率要低好几个百分点
template <class Many> Plan think(const Many& many, int types, const Net* net, Budget bud, Law& law) {
  Plan a;
  auto gs = bud.blindMode ? Blind::infer(many,types,law,bud) : imagine(many,types,bud.seed,law,bud.neat,bud.real);
  a.neat=bud.neat; a.real=bud.real; a.save=bud.neat>.5;
  bud.routine=law.sure || bud.phase>.65;
  for (auto& g : gs) a.left += double(g.b.n - (g.s.last >= 0)) / double(gs.size());
  const State& s = gs[0].s; const double poor = a.save && s.moves + s.shuffles + s.undos ? bud.poor : 0;
  if (s.moves || s.shuffles || s.undos || s.mixed || !suits(gs, types) ||
      std::any_of(s.out.begin(), s.out.end(), [](int n) { return n != 0; })) bud.adapt = 0;
  // 有历史发牌信息的普通模式保留原来的发牌器与评分，盲打模式不走这里。
  if (bud.real) bud.adapt = 0;
  if (bud.afterItem) net=nullptr;
  if (bud.adapt & BELIEF) bud.ruled = .66;
  const Policy p = policyFor(bud);
  // 第一次只改三个计数。决定仍要用道具时再恢复，不复制几十份牌位。
  std::vector<Dealer> table;
  const std::array<int, ITEMS> inventory{s.moves, s.shuffles, s.undos};
  if (a.save) for (auto& g : gs) g.s.moves = g.s.shuffles = g.s.undos = 0;
  Road road;
  a.c = search(gs, types, p, net, bud, false, poor, &road, &table);
  const bool retry = !a.c.empty() && a.c[0].runs && a.c[0].value < poor;
  if (a.save && (retry || a.c.empty())) for (auto& g : gs) {
    g.s.moves = inventory[MOVE]; g.s.shuffles = inventory[SHUFFLE]; g.s.undos = inventory[UNDO];
  }
  if (retry) a.save = false, road = {}, a.c = search(gs, types, p, net, bud, false, 0, &road, &table);
  if (a.c.empty()) a.item = rescueAdvice(gs, types, p, net, bud, &a.next);
  else a.line = ahead(gs, table, a.c[0], types, p, net, bud, road);
  return a;
}

}  // namespace sheep
