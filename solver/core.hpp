// 羊了个羊决策核心：给定已知的牌（位置、遮挡、部分图案），估计每一步的胜率。
//
// 这里是牌位、局面、规则和一个很快的启发式策略。看不见的图案怎么补全见 deal.hpp；在补全后的局面上怎么搜索见 tree.hpp。
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <span>
#include <thread>
#include <vector>

namespace sheep {

constexpr int MAXN = 640;      // 最多支持的牌数
constexpr int MAXT = 40;       // 最多支持的图案种类
constexpr int CAP = 7;         // 槽位数，放满且不能消除即失败
constexpr int TILE = 8;        // 一张牌宽 8 个单位
constexpr int UNKNOWN = -1;
constexpr double SEEN = 0.4;   // 露出这么大面积才认得出图案

struct Rng {  // xorshift，比标准库快得多，推演时够用
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull ^ 0xD1B54A32D192ED03ull) { if (!s) s = 1; for (int i = 0; i < 4; i++) next(); }
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  int below(int n) { return int((next() >> 33) % uint64_t(n)); }
  double real() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

// 推断牌塔、补全底牌、分段搜索都要同步多轮。让同一次决定里的线程反复接活，
// 每轮仍等所有人完成才交回控制权。每个调用方有自己的队伍，多局并行时互不影响。
class Workers {
  std::mutex mu;
  std::condition_variable start, finished;
  std::vector<std::thread> pool;
  std::function<void(int)> task;
  std::exception_ptr error;
  size_t round = 0;
  int count = 0, pending = 0;
  bool closing = false;

  void invoke(int id) {
    try { task(id); }
    catch (...) { std::lock_guard<std::mutex> lock(mu); if (!error) error = std::current_exception(); }
  }
  void worker(int id, size_t seen) {
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
      start.wait(lock, [&] { return closing || round != seen; });
      if (closing) return;
      seen = round;
      if (id >= count) continue;
      lock.unlock(); invoke(id); lock.lock();
      if (!--pending) finished.notify_one();
    }
  }
public:
  ~Workers() {
    { std::lock_guard<std::mutex> lock(mu); closing = true; }
    start.notify_all();
    for (auto& t : pool) t.join();
  }
  void run(int n, const std::function<void(int)>& job) {
    std::unique_lock<std::mutex> lock(mu);
    if (task) {  // 调用方自己也参与第 0 份工作。若它又分了一轮任务，不能替换尚未结束的外层任务。
      lock.unlock();
      for (int i = 0; i < n; i++) job(i);
      return;
    }
    while (int(pool.size()) + 1 < n) pool.emplace_back(&Workers::worker, this, int(pool.size()) + 1, round);
    count = n; pending = n - 1; error = nullptr; task = job; round++;
    lock.unlock(); start.notify_all(); invoke(0); lock.lock();
    finished.wait(lock, [&] { return !pending; });
    task = {};
    if (error) std::rethrow_exception(error);
  }
};

inline Workers& workers() { static thread_local Workers group; return group; }
template <class F> void team(int n, const F& job) {
  if (n <= 1) { job(0); return; }
  workers().run(n, std::cref(job));
}

// n 件互不相干的事，分给几个线程一起做
template <class F> void share(int threads, int n, const F& job) {
  if (threads <= 1 || n <= 1) { for (int i = 0; i < n; i++) job(i); return; }
  std::atomic<int> next{0};
  team(std::min(threads, n), [&](int) {
    for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) job(i);
  });
}

struct Pos { int x, y, z; };  // z 越大越靠上

struct Over { int16_t id; uint64_t mask; };  // 直接压在上面的牌，以及它挡住的格子

// 相邻关系只在建图时写一次，按行连续存放。复制一个猜测不再需要为每张牌分配三个小数组。
template<class T> struct Neighbors {
  std::vector<int> start;
  std::vector<T> flat;
  std::span<const T> operator[](size_t i) const {
    return std::span<const T>(flat).subspan(size_t(start[i]), size_t(start[i+1] - start[i]));
  }
  void reset(int n) { start.assign(size_t(n) + 1, 0); flat.clear(); flat.reserve(size_t(n) * 2); }
  void finish(int i) { start[size_t(i) + 1] = int(flat.size()); }
};

struct Board {
  int n = 0;
  std::vector<Pos> pos;
  Neighbors<int> above;      // 压住它的所有牌
  Neighbors<int16_t> under;  // 直接压着的牌（去掉可由传递得到的关系）
  Neighbors<Over> over;      // 直接压住它的牌
  std::vector<int> blockers;               // 直接压住它的牌数
  std::vector<int> height;                 // 从它往下最长的一串牌数，含自己
  std::vector<uint8_t> hb, load;           // 高度分 10 档；底下总共压着多少张 × 直接压着几张，分 40 档
  // 快速路径直接访问 under.flat；前四个邻居另外存一份，不足的用 n 填
  std::vector<std::array<int16_t, 4>> four;

  static bool overlap(const Pos& a, const Pos& b) { return std::abs(a.x - b.x) < TILE && std::abs(a.y - b.y) < TILE; }

  // b 被 a 盖住的格子，8x8 位图。只和两张牌错开多少有关，先算好一张表
  static uint64_t mask(const Pos& a, const Pos& b) {
    static const auto table = [] {
      std::array<std::array<uint64_t, 2 * TILE - 1>, 2 * TILE - 1> t{};
      for (int dy = 1 - TILE; dy < TILE; dy++) for (int dx = 1 - TILE; dx < TILE; dx++) for (int v = 0; v < TILE; v++) for (int u = 0; u < TILE; u++)
        if (u >= dx && u < dx + TILE && v >= dy && v < dy + TILE) t[size_t(dy + TILE - 1)][size_t(dx + TILE - 1)] |= 1ull << (v * TILE + u);
      return t;
    }();
    const int dx = a.x - b.x, dy = a.y - b.y; return std::abs(dx) < TILE && std::abs(dy) < TILE ? table[size_t(dy + TILE - 1)][size_t(dx + TILE - 1)] : 0;
  }

  // 从上往下扫。每个横、纵坐标各记哪些上层牌覆盖它，取交集就是遮挡集合。
  // 同层先全部查询再一起登记，因而同层永远不会互相压住。远处的移出牌等稀疏坐标走通用路径。
  using Bits = std::array<uint64_t, (MAXN + 63) / 64>;
  void covers(const std::vector<int>& order, std::vector<Bits>& up) const {
    constexpr int SPAN = 128, PAD = TILE - 1;
    if (!n) return;
    int x0 = pos[0].x, y0 = pos[0].y;
    for (auto& p : pos) x0 = std::min(x0, p.x), y0 = std::min(y0, p.y);
    if (n < 32 || std::any_of(pos.begin(), pos.end(), [&](auto& p) {
          return int64_t(p.x) - x0 >= SPAN || int64_t(p.y) - y0 >= SPAN;
        })) {
      for (int j = 0; j < n; j++) for (int i : order) {
        if (pos[i].z <= pos[j].z) break;
        if (overlap(pos[i], pos[j])) up[j][i >> 6] |= 1ull << (i & 63);
      }
      return;
    }
    std::array<Bits, SPAN + 2 * PAD> x{}, y{};
    for (int start = 0, end = 0; start < n; start = end) {
      while (end < n && pos[order[end]].z == pos[order[start]].z) {
        const int j = order[end++]; const Pos p = pos[j];
        const auto& a = x[p.x - x0 + PAD]; const auto& b = y[p.y - y0 + PAD];
        for (size_t w = 0; w < a.size(); w++) up[j][w] = a[w] & b[w];
      }
      for (int k = start; k < end; k++) {
        const int i = order[k]; const Pos p = pos[i]; const uint64_t bit = 1ull << (i & 63);
        for (int a = 0; a <= 2 * PAD; a++)
          x[p.x - x0 + a][i >> 6] |= bit, y[p.y - y0 + a][i >> 6] |= bit;
      }
    }
  }

  void build() {
    n = int(pos.size());
    above.reset(n); under.reset(n); over.reset(n); blockers.assign(n, 0); height.assign(n, 1);
    std::vector<int> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return pos[a].z > pos[b].z; });
    std::vector<Bits> up(n, Bits{});
    covers(order, up);
    const int words = (n + 63) / 64;
    for (int j = 0; j < n; j++) {
      // 原边 j←i 有中间牌 k，当且仅当 i 也在某个 k 的遮挡集合里。按牌号递增输出，保证同分选牌顺序不变。
      Bits indirect{};
      for (int w = 0; w < words; w++) for (uint64_t m = up[j][w]; m; m &= m - 1) {
        const int k = 64 * w + __builtin_ctzll(m);
        above.flat.push_back(k);
        for (size_t u = 0; u < indirect.size(); u++) indirect[u] |= up[k][u];
      }
      above.finish(j);
      for (int i : above[j]) if (!(indirect[i >> 6] >> (i & 63) & 1)) {
        blockers[j]++; under.start[i + 1]++;
        over.flat.push_back({int16_t(i), mask(pos[i], pos[j])});
      }
      over.finish(j);
    }
    for (int i = 0; i < n; i++) under.start[i + 1] += under.start[i];
    under.flat.resize(over.flat.size());
    auto write = under.start;
    for (int j = 0; j < n; j++) for (auto& a : over[j]) under.flat[write[a.id]++] = int16_t(j);
    std::reverse(order.begin(), order.end());
    for (int i : order) for (int u : under[i]) height[i] = std::max(height[i], height[u] + 1);
    hb.assign(size_t(n), 0); load.assign(size_t(n), 0); std::vector<Bits> down(static_cast<size_t>(n), Bits{});
    for (int i : order) {
      const int h = height[size_t(i)]; hb[size_t(i)] = uint8_t(h <= 4 ? h - 1 : h <= 6 ? 4 : h <= 8 ? 5 : h <= 11 ? 6 : h <= 15 ? 7 : h <= 19 ? 8 : 9);
      auto& m = down[size_t(i)]; for (int u : under[size_t(i)]) { for (size_t w = 0; w < m.size(); w++) m[w] |= down[size_t(u)][w]; m[size_t(u) >> 6] |= 1ull << (u & 63); }
      int c = 0; for (uint64_t w : m) c += __builtin_popcountll(w); const int a = c == 0 ? 0 : c <= 2 ? 1 : c <= 5 ? 2 : c <= 10 ? 3 : c <= 20 ? 4 : c <= 40 ? 5 : c <= 80 ? 6 : 7; load[size_t(i)] = uint8_t(a * 5 + std::min<int>(4, int(under[size_t(i)].size())));
    }
    four.assign(n, {});
    for (int i = 0; i < n; i++) {
      for (int k = 0; k < 4; k++) four[i][k] = k < int(under[i].size()) ? under[i][k] : int16_t(n);
    }
  }

  // 露在外面的面积比例（0..1）
  double visible(int j, const std::vector<char>& gone) const {
    uint64_t m = 0;
    for (int i : above[j]) if (!gone[i]) m |= mask(pos[i], pos[j]);
    return (64 - __builtin_popcountll(m)) / 64.0;
  }
};

// 启发式策略的权重，由 bench tune 在模拟牌局上调出来
struct Policy {
  enum {
    TABLE = 0,         // [槽内已有 0/1 张][可点的同图案 1/2/3+][看得见但还压着的同图案 0/1/2+][槽位宽松→紧张 4 档]
    NEWFREE = 72,      // 点掉后每露出一张可点的牌
    UNSEEN = 73,       // 露出的牌图案未知
    PEEK = 74,         // 露出的牌图案已知，按它离凑成三张还差多少分 4 档
    HALF = 78,         // 还差一张就能露出的牌，同样分 4 档
    HEIGHT = 82,       // 优先挖高的牌塔，按槽位分 4 档
    TOP = 86,
    N = 87
  };
  std::array<double, N> w{};
  static Policy tuned();   // 图案完全随机时用
  static Policy sorted();  // 图案照规律发的时候用
};

// 当前局面。types[i] 为 -1 表示还没看到图案；gone 的牌也要保留图案，用来推算剩余数量。
struct State {
  std::vector<char> gone;
  std::vector<int> type;
  std::vector<int> bar;         // 槽里的图案，从左到右
  std::array<int, MAXT> out{};  // 已移出、随时能点回来的牌，按图案计数
  std::array<int, MAXT> used{}; // 不在 Board 里、但已经见过的牌（消掉的、槽里的、移出的）
  int moves = 0, shuffles = 0, undos = 0;  // 还能用几次“移出/复活”、“洗牌”和“撤回”
  int last = -1;                // 刚从牌堆拿走、还在槽里的那张（在 Board 里，gone），撤回就是把它放回去；-1 = 没有
  int held = -1;                // 刚撤回的那张：下一步先不选它，不然等于白用；-1 = 没有
  bool mixed = false;           // 洗过牌：看不见的牌真的是随机的了
};

// 槽：同图案挨着放，凑满三张消除。返回是否消除。
template <class T> bool insertBar(T* bar, int& n, int t) {
  int at = n, same = 0;
  for (int k = 0; k < n; k++) if (bar[k] == t) { at = k + 1; same++; }
  if (same == 2) { for (int k = at; k < n; k++) bar[k - 2] = bar[k]; n -= 2; return true; }
  for (int k = n; k > at; k--) bar[k] = bar[k - 1];
  bar[at] = T(t); n++;
  return false;
}

// 把权重展开成表。推演里最费时的是难以预测的条件分支，查表能省掉它们。
struct Lut {
  float own[3][4][3][5];     // [槽内张数][可点张数，最多 3][看得见但压着的张数，最多 2][槽位松紧，4 = 再放就满]
  float below[2][4][12];     // [和自己同图案][下面那张的状态 cls][槽内张数 * 4 + 可点张数]
  std::array<float, 4> tall; float top;
  static int near(int c, int f) { return c == 2 ? 3 : std::min(c + f, 3) - 1; }  // 离消除有多近：3 = 再来一张就消
  explicit Lut(const Policy& p) {
    const double* w = p.w.data();
    for (int c = 0; c < 3; c++) for (int f = 0; f < 4; f++) {
      for (int k = 0; k < 3; k++) for (int m = 0; m < 5; m++)
        own[c][f][k][m] = c == 2 ? 1000.f : m == 4 ? -1000.f : f == 0 ? 0.f : float(w[Policy::TABLE + c * 36 + (f - 1) * 12 + k * 4 + m]);
      // 点掉自己之后：下面那张露出来，可点的多一张；如果和自己同图案，槽里还多一张、可点的又少一张
      for (int same = 0; same < 2; same++) {
        int n = same ? near(c == 2 ? 0 : c + 1, f) : near(c, f + 1), at = c * 4 + f;
        below[same][0][at] = 0;
        below[same][1][at] = float(w[Policy::NEWFREE] + w[Policy::UNSEEN]);
        below[same][2][at] = float(w[Policy::NEWFREE] + w[Policy::PEEK + n]);
        below[same][3][at] = float(w[Policy::HALF + n]);
      }
    }
    for (int m = 0; m < 4; m++) tall[m] = float(w[Policy::HEIGHT + m]);
    top = float(w[Policy::TOP]);
  }
};

// 一次推演用的可变状态，尽量紧凑
struct Sim {
  const Board& b;
  const Lut lut;
  struct Data {
    int8_t type[MAXN + 1];
    uint8_t cls[MAXN + 1];  // 对压着它的牌来说：1 = 点掉就露出、图案未知；2 = 同上但图案已知；3 = 还差一张才露出、图案已知；0 = 其他
    uint8_t blk[MAXN];    // 还剩几张直接压着
    uint8_t shut[MAXN];   // 其中几张自己也被压着
    uint8_t vis[MAXN];    // 压着但认得出图案
    int16_t open[MAXN], where[MAXN];
    int nopen, slot, left;     // left 只数牌堆里的牌
    int moves, shuffles, undos, nout;
    int last, held;            // 刚拿走、能撤回的那张；刚撤回的那张，下一步先不选它。-1 = 没有
    int8_t cnt[MAXT], fr[MAXT], pk[MAXT], out[MAXT], bar[CAP + 1];
    int16_t uns[MAXT];         // 这种完整牌位里，每种图案还有几张没露过面
  } d;
  int tot[MAXT] = {};          // 每种图案一共几张，含已经拿走的
  uint64_t salt = 1;           // 洗牌用的随机种子
  int kinds = MAXT;            // 实际用到的图案编号都小于它

  Sim(const Board& b, const Policy& p) : b(b), lut(p) {}

  void mark(int u) { static constexpr uint8_t C[4][2] = {{0, 0}, {1, 2}, {0, 3}, {0, 0}}; d.cls[u] = C[std::min<int>(d.blk[u], 3)][d.vis[u]]; }

  void addOpen(int i) { d.where[i] = int16_t(d.nopen); d.open[d.nopen++] = int16_t(i); d.fr[int(d.type[i])]++; }

  void peek(int j) {  // 压着它的牌都能点时，才看得清它露出多少
    if (d.vis[j] || d.shut[j]) return;
    uint64_t m = 0;
    for (auto& o : b.over[j]) if (d.blk[o.id] == 0 && d.where[o.id] >= 0) m |= o.mask;
    if (64 - __builtin_popcountll(m) >= SEEN * 64) { d.vis[j] = 1; d.pk[int(d.type[j])]++; d.uns[int(d.type[j])]--; mark(j); }
  }

  // 装入局面；ty 必须已经补全。s.type 已知的压着的牌视为看得见。
  void load(const State& s, const std::vector<int8_t>& ty) {
    int n = b.n;
    if (n) std::memcpy(d.type, ty.data(), size_t(n));  // 牌堆空了时，可能还要点回移出的牌
    kinds = 0; for (int i = 0; i < n; i++) kinds = std::max(kinds, d.type[i] + 1);
    for (int t : s.bar) kinds = std::max(kinds, t + 1);
    for (int t = 0; t < MAXT; t++) if (s.out[t]) kinds = std::max(kinds, t + 1);
    std::memset(d.fr, 0, sizeof d.fr); std::memset(d.pk, 0, sizeof d.pk);
    std::memset(d.vis, 0, n); std::memset(d.shut, 0, n);
    std::memset(d.cnt, 0, sizeof d.cnt);
    d.slot = int(s.bar.size()); d.nopen = 0; d.left = 0; d.moves = s.moves; d.shuffles = s.shuffles; d.undos = s.undos; d.last = s.last; d.held = -1; d.nout = 0;
    for (int k = 0; k < d.slot; k++) { d.bar[k] = int8_t(s.bar[k]); d.cnt[s.bar[k]]++; }
    for (int t = 0; t < MAXT; t++) { d.out[t] = int8_t(s.out[t]); d.fr[t] = int8_t(s.out[t]); d.nout += s.out[t]; }
    for (int i = 0; i < n; i++) { d.blk[i] = uint8_t(b.blockers[i]); d.where[i] = -1; }
    for (int i = 0; i < n; i++) if (s.gone[i]) for (int u : b.under[i]) d.blk[u]--;
    for (int i = 0; i < n; i++) if (!s.gone[i]) { d.left++; if (!d.blk[i]) addOpen(i); else for (int u : b.under[i]) d.shut[u]++; }
    if (s.held >= 0 && d.where[s.held] >= 0) { close(s.held); hold(s.held); }
    for (int i = 0; i < n; i++) if (!s.gone[i] && d.blk[i] && s.type[i] != UNKNOWN) { d.vis[i] = 1; d.pk[int(d.type[i])]++; }
    for (int i = 0; i < n; i++) if (!s.gone[i]) mark(i); else d.cls[i] = 0;
    d.cls[n] = 0; d.type[n] = 0; count();
    for (int t = 0; t < MAXT; t++) tot[t] = s.used[t];
    for (int i = 0; i < n; i++) tot[int(d.type[i])]++;
  }

  void count() { std::memset(d.uns, 0, sizeof d.uns); for (int i = 0; i < b.n; i++) if (d.blk[i] && !d.vis[i]) d.uns[int(d.type[i])]++; }

  void close(int i) { int k = d.where[i]; d.open[k] = d.open[--d.nopen]; d.where[d.open[k]] = int16_t(k); d.where[i] = -1; d.fr[int(d.type[i])]--; }

  template<bool ordered> bool takeBoard(int i) {  // false：槽满，失败
    if (d.held >= 0) release();
    int t = d.type[i];
    close(i); d.left--;
    if constexpr (ordered) d.last = drop(t) ? -1 : i;
    else {
      // 无道具推演不会移出、撤回，也不读槽位顺序，只维护每种图案数量与槽长。
      const int count=d.cnt[t]+1;
      d.slot += count==3 ? -2 : 1;
      d.cnt[t]=count==3 ? 0 : int8_t(count);
      d.last=-1;
    }
    const int16_t* flat = b.under.flat.data(); const int* from = b.under.start.data();
    int lo = from[i], hi = from[i + 1];
    for (int e = lo; e < hi; e++) if (int u = flat[e]; --d.blk[u] == 0) {
      if (d.vis[u]) d.pk[int(d.type[u])]--; else d.uns[int(d.type[u])]--;
      addOpen(u);
      for (int g = from[u]; g < from[u + 1]; g++) d.shut[flat[g]]--;
    } else mark(u);
    for (int e = lo; e < hi; e++) { int u = flat[e]; if (d.blk[u]) peek(u); else for (int g = from[u]; g < from[u + 1]; g++) peek(flat[g]); }
    return d.slot < CAP;
  }

  bool take(int i) { return takeBoard<true>(i); }
  // 仅供一次性模拟。调用后不得执行依赖 bar 顺序的操作。
  bool dryStep(int i) {
    if(i>=0)return takeBoard<false>(i);
    // 已经移出的牌可以点回。无道具推演不维护槽位顺序，不能和有序的 drop 混用。
    if(d.held>=0)release();
    const int t=-1-i;
    --d.out[t];--d.fr[t];--d.nout;
    const int n=d.cnt[t]+1;
    d.slot+=n==3?-2:1;
    d.cnt[t]=n==3?0:int8_t(n);
    d.last=-1;
    return d.slot<CAP;
  }
  bool drop(int t) { bool hit = insertBar(d.bar, d.slot, t); d.cnt[t] = hit ? 0 : int8_t(d.cnt[t] + 1); return hit; }

  bool takeOut(int t) { if (d.held >= 0) release(); d.out[t]--; d.fr[t]--; d.nout--; drop(t); d.last = -1; return d.slot < CAP; }

  // 撤回：刚拿走的那张放回原位，槽里少一张。底下露出来过的牌又被压住，但图案已经知道了
  void useUndo() {
    const int i = d.last, t = d.type[i]; d.undos--; d.last = -1;
    int k = d.slot - 1; while (k > 0 && d.bar[k] != t) k--;
    for (d.slot--; k < d.slot; k++) d.bar[k] = d.bar[k + 1];
    d.cnt[t]--; d.left++; hold(i);
    const int16_t* flat = b.under.flat.data(); const int* from = b.under.start.data();
    for (int e = from[i]; e < from[i + 1]; e++) {
      int u = flat[e];
      if (d.blk[u]++ == 0) { close(u); d.vis[u] = 1; d.pk[int(d.type[u])]++; for (int g = from[u]; g < from[u + 1]; g++) d.shut[flat[g]]++; }
      mark(u);
    }
  }

  // 刚撤回的那张在场上、也没被压住，只是先不放进可选的牌里；等别的牌动过了再放回去
  void hold(int i) { d.held = i; d.where[i] = MAXN; d.fr[int(d.type[i])]++; }
  void release() { d.where[d.held] = int16_t(d.nopen); d.open[d.nopen++] = int16_t(d.held); d.held = -1; }

  // 移出：槽里最左边三张放到一旁，随时可以点回来
  void useMove() {
    if (d.held >= 0) release();
    d.moves--; d.last = -1;
    int k = std::min(3, d.slot);
    for (int a = 0; a < k; a++) { int t = d.bar[a]; d.cnt[t]--; d.out[t]++; d.fr[t]++; d.nout++; }
    for (int a = k; a < d.slot; a++) d.bar[a - k] = d.bar[a];
    d.slot -= k;
  }

  // 洗牌：牌堆里剩下的牌位置不变，图案重新打乱
  void useShuffle() {
    if (d.held >= 0) release();
    d.shuffles--;
    int16_t id[MAXN]; int m = 0;
    for (int i = 0; i < b.n; i++) if (d.blk[i] || d.where[i] >= 0) id[m++] = int16_t(i);
    Rng r(salt = salt * 6364136223846793005ull + 1442695040888963407ull);
    for (int k = m - 1; k > 0; k--) std::swap(d.type[id[k]], d.type[id[r.below(k + 1)]]);
    for (int t = 0; t < MAXT; t++) { d.fr[t] = d.out[t]; d.pk[t] = 0; }
    for (int k = 0; k < m; k++) { int i = id[k]; if (!d.blk[i]) d.fr[int(d.type[i])]++; else if (d.vis[i]) d.pk[int(d.type[i])]++; }
    count();
  }

  // f(编号, 分数)；编号 >= 0 是牌堆里的牌，-1-t 表示点回一张已移出的 t
  template <class F> void scores(F f) const {
    const int* height = b.height.data(); const auto* four = b.four.data(); const int16_t* flat = b.under.flat.data(); const int* from = b.under.start.data();
    int maxh = 1;
    for (int k = 0; k < d.nopen; k++) maxh = std::max(maxh, height[d.open[k]]);
    int room = CAP - 1 - d.slot;  // 还能放几张而不失败
    int bucket = room >= 5 ? 0 : room >= 3 ? 1 : room == 2 ? 2 : room == 1 ? 3 : 4;
    float own[MAXT], tall = lut.tall[std::min(bucket, 3)] / float(maxh); uint8_t code[MAXT];
    for (int t = 0; t < kinds; t++) {
      int fr = std::min<int>(d.fr[t], 3);
      own[t] = lut.own[d.cnt[t]][fr][std::min<int>(d.pk[t], 2)][bucket]; code[t] = uint8_t(d.cnt[t] * 4 + fr);
    }
    for (int k = 0; k < d.nopen; k++) {
      int i = d.open[k], t = d.type[i]; float s = own[t] + tall * float(height[i]) + (height[i] == maxh ? lut.top : 0.f);
      auto one = [&](int u) { int q = d.type[u]; return lut.below[q == t][d.cls[u]][code[q]]; };
      auto& v = four[i]; s += (one(v[0]) + one(v[1])) + (one(v[2]) + one(v[3]));
      for (int e = from[i] + 4; e < from[i + 1]; e++) s += one(flat[e]);
      f(i, s);
    }
    if (d.nout) for (int t = 0; t < kinds; t++) if (d.out[t]) f(-1 - t, own[t]);
  }

  // 照快速策略挑分数最高的一张；false = 走不下去。能消的分数高出 1000，有的话只比它们
  bool best(int& pick) const {
    // 常见种类数先在同一段内统计。cnt、fr 都由 load 对全部 MAXT 种清零。
    // 唯一能消的一张直接返回，避免给其余开放位置计算高度和分数。
    static_assert(MAXT>=16);
    int hits=0;
    for(int t=0;t<16;t++)hits+=d.cnt[t]==2?d.fr[t]:0;
    for(int t=16;t<kinds;t++)hits+=d.cnt[t]==2?d.fr[t]:0;
    bool any=hits!=0;
    if(hits==1 && !d.nout && d.held<0){
      for(int k=0;k<d.nopen;k++)if(d.cnt[int(d.type[d.open[k]])]==2){pick=d.open[k];return true;}
    }
    if (!any && d.slot >= CAP - 1) return false;
    float top = -1e30f; pick = 0;
    if (any) {
      const int* height = b.height.data(); const auto* four = b.four.data(); const int16_t* flat = b.under.flat.data(); const int* from = b.under.start.data(); int16_t id[MAXN]; int m = 0, maxh = 1;
      for (int k = 0; k < d.nopen; k++) { const int i = d.open[k]; maxh = std::max(maxh, height[i]); id[m] = int16_t(i); m += d.cnt[int(d.type[i])] == 2; }
      if (m == 1 && !d.nout) { pick = id[0]; return true; }
      const int room = CAP - 1 - d.slot, bucket = room >= 5 ? 0 : room >= 3 ? 1 : room == 2 ? 2 : 3; const float tall = lut.tall[bucket] / float(maxh);
      for (int k = 0; k < m; k++) {
        const int i = id[k], t = d.type[i]; float s = lut.own[2][std::min<int>(d.fr[t], 3)][std::min<int>(d.pk[t], 2)][room >= 1 ? bucket : 4] + tall * float(height[i]) + (height[i] == maxh ? lut.top : 0.f);
        auto one = [&](int u) { const int q = d.type[u]; return lut.below[q == t][d.cls[u]][d.cnt[q] * 4 + std::min<int>(d.fr[q], 3)]; };
        auto& v = four[i]; s += (one(v[0]) + one(v[1])) + (one(v[2]) + one(v[3]));
        for (int e = from[i] + 4; e < from[i + 1]; e++) s += one(flat[e]);
        if (s > top) top = s, pick = i;
      }
      if (d.nout) for (int t = 0; t < kinds; t++) if (d.out[t] && d.cnt[t] == 2 && 1000.f > top) top = 1000.f, pick = -1 - t;
      if (top > -1e29f) return true;    // 能消的那张可能正是刚撤回、先不选的：那就照常挑
    }
    top = -1e30f; scores([&](int i, float s) { bool more = s > top; pick = more ? i : pick; top = more ? s : top; });
    return top >= -500;
  }

  bool step(int i) { return i >= 0 ? take(i) : takeOut(-1 - i); }

  bool done() const { return !d.left && !d.nout; }

  // 只在无道具的模拟中用。牌都能点且总数恰好成组时，先消对子，
  // 再给槽里的单张补两张，最后按整组拿。六格全是单张则迈不出第一步。
  bool openFinish() const {
    if(d.left!=d.nopen || d.nout || d.held>=0 || d.slot>=CAP) return false;
    bool room=d.slot<CAP-1;
    for(int t=0;t<kinds;t++){
      if((d.cnt[t]+d.fr[t])%3)return false;
      room|=d.cnt[t]==2;
    }
    return room;
  }

  // 走投无路时用道具：先移出，再洗牌，最后撤回（推演里这个顺序最好）；都没有了就当作多移出一次，并记一笔“差一个道具”
  void rescue(int& lack) {
    if (d.moves > 0) { useMove(); return; }
    if (d.shuffles > 0) { useShuffle(); return; }
    if (d.undos > 0 && d.last >= 0) { useUndo(); return; }
    lack++; d.moves++; useMove();
  }

  // 用快速策略打到底，返回一共差几个道具：0 就是赢。差得越少说明局面越好，
  // 比只看输赢细得多——难关里几乎每次都是输，光看输赢分不出哪一步更好。
  int playout(int limit = 6, int lack = 0) {
    while (!done()) {
      if (d.nopen + (d.held >= 0) == d.left && (d.slot < CAP - 1 || std::any_of(d.cnt, d.cnt + kinds, [](int8_t c) { return c == 2; }))) return lack;   // 剩下的全亮着
      int pick; if (!best(pick)) { rescue(lack); if (lack > limit) return lack; continue; }
      step(pick);
    }
    return lack;
  }
};

// 一种完整的牌位（看不见的部分是猜的），加上当前局面
// lit[i] = 0 表示第 i 张是暗的，现在不能点；没写的都不限制。past：不在 Board 里、但见过的牌，每张的图案和原来在从下往上第几层
struct Guess {
  Board b; State s; std::vector<char> lit; std::vector<std::array<int, 2>> past;
  int kinds = 0;              // 猜这一关有几种图案，0 = 照给的数
  bool blind = false;         // 有未定位的牌。连点只用当前已亮的牌。
  bool uncertain = false;     // 还包括为凑齐总数临时补出的深层牌。不能用来证明必胜。
  std::vector<Pos> pastAt{};  // 与 past 对应，保留已拿走的牌的位置
  int count(int types) const { return kinds ? kinds : types; }   // 可能比给的数多：凡是照这副牌位发牌、打分的，都得用它
};

}  // namespace sheep
#include "deal.hpp"
namespace sheep {

struct Candidate {
  int tile; float prior = 0; double win = 0, value = 0; int runs = 0;
  int routeMoves = -1;  // 已找到的完整路线要用几次移出，-1 表示没有完整路线
};

struct Budget {
  int rollouts = 4000, threads = 1;
  int millis = 0;           // 最多想多久；0 = 不限时间，只按次数
  double safe = 0.8;        // 最好的一步价值不到这么多，就是不太稳，要多想：越低想得越久，低 0.4 以上就想 hard 倍的时间
  int hard = 1;
  long ending = 200000;     // 残局最多看几个局面，见 ending.hpp
  double poor = 0.5;        // 照规律发的牌，平时省着用道具（当作一个也没有来想）；价值不到这么多就别省了，见 tree.hpp 的 think
  int width = 8;            // 一个局面里只细看最看好的几种走法：眼前这一步听网络的，再往下听快速策略的
  double lack = 0.5;        // 每差一个道具，局面价值打几折
  double explore = 0.5;     // 树搜索里探索的力度
  double calm = 2.0;        // 局面越没希望就越收着：探索的力度再乘上 calm × 平均价值，最多乘 1。不然价值都挤在 0 附近，好坏的差别比探索那一项还小，等于乱走
  double heat = 4.0;        // 快速策略的分数换成先验概率时的温度
  double lin = 0.3;         // 第一步的先验听网络的：差 lin 个道具相当于一档
  double own = 0.3;         // 中途的先验里再加上网络的意见：差 own 个道具相当于一档
  int most = 1;             // 一次最多给出几步，可以连着点
  double again = 1.0;       // 后面的每一步，想的时间和次数是第一步的多少倍
  double sure = 0.7;        // 前面翻出了没见过的牌、还没看就接着点：最好的一步至少要占推演次数的多少
  double easy = 0.2;        // 照真机的规律发的牌（neat 过半）用这个：少看几眼照样都能过，快一成
  int brim = 5;             // 这时候槽里已经有这么多张的话，还得是正好能消除的
  double neat = 1;          // 这一局有多像照规律发的，见 tree.hpp 的 neat
  bool real = false;        // 是不是真机的那种规律，见 deal.hpp
  bool routine = false;     // 当前局已确认按规律发牌，限时搜索可以较早检查是否值得继续
  double ruled = 0.1;       // neat 比它高就不用网络，用快速策略打到底来估分，见 tree.hpp 的 search
  uint64_t seed = 1;
  int adapt = 0;
  bool blindMode=false;
  bool afterItem=false;
  double phase=0;
};

// 值得考虑的几步，快速策略最看好的在最前面，prior 是归一化的先验概率。空表示不用道具就走不下去了。
inline std::vector<Candidate> candidates(const Guess& g, int types, const Policy& p, const Budget& bud) {
  const Board& b = g.b; const State& s = g.s;
  Sim now(b, p); Dealer deal(g, types, now); Rng r(1); deal.deal(now, r);
  std::vector<Candidate> all, keep; bool hit = false;
  auto typeOf = [&](int i) { return i < 0 ? -1 - i : s.type[i]; };
  auto dark = [&](int i) { return i >= 0 && i < int(g.lit.size()) && !g.lit[size_t(i)]; };
  now.scores([&](int i, float v) { if (typeOf(i) != UNKNOWN && !dark(i)) { all.push_back({i, v}); hit |= now.d.cnt[typeOf(i)] == 2; } });
  std::stable_sort(all.begin(), all.end(), [](auto& x, auto& y) { return x.prior > y.prior; });
  const float top = all.empty() ? 0 : all[0].prior; double sum = 0;
  for (auto& x : all) {
    int t = typeOf(x.tile);
    if (hit ? now.d.cnt[t] != 2 : now.d.slot >= CAP - 1) continue;  // 能消除时只考虑消除；不能消除时，再放就满的不行
    auto plain = [&](int i) { return i < 0 || b.under[i].empty(); };
    bool dup = false;                                 // 同图案且下面都没有牌的，效果相同
    if (plain(x.tile)) for (auto& o : keep) dup |= plain(o.tile) && typeOf(o.tile) == t;
    if (dup) continue;
    x.prior = float(std::exp((x.prior - top) / bud.heat)); sum += x.prior; keep.push_back(x);
  }
  for (auto& x : keep) x.prior /= float(sum);
  return keep;
}

inline Policy Policy::tuned() {
  Policy p;
  // bench tune 在模拟关卡上调出来的；改了特征就要重新调
  p.w = {  // TABLE：每行是 [槽内 0/1 张][可点 1/2/3+]，12 个数是 [看得见 0/1/2+]×[槽位 4 档]
      2.71, 3.65, -2.19, -6.02, -3.41, 3.06, -3.29, -4.82, 4.14, 5.73, -3.76, -4.42,
      -2.58, 3.09, -1.95, -6.45, 1.41, 3.69, 0.451, -5.19, 6.63, 1.59, 2.6, -5.87,
      8.4, 5.59, 6.9, -5.25, 12.7, 5.46, 5.13, -3.77, 13.4, 6.03, 6.3, -4.43,
      0.176, 3.19, -0.116, -1.45, 1.28, 7.08, 6.62, -6.42, 3.54, 2.47, 0.329, -8.33,
      9.31, 1.38, 7.72, 16, 2.51, -0.265, 0.0405, 9.4, 9.28, 1.4, 4.58, 9.84,
      7.65, 4.15, 12.6, 16.9, 11.8, 1.09, 8.97, 15.6, 11.9, 0.553, 11, 12.4,
      2.29, 1.62, -3.52, -1.94, 3.01, 13.4,  // NEWFREE UNSEEN PEEK×4
      -2.84, -0.795, 1.53, 3.17, 9.81, 18.5, 17.6, 13.3, -0.414};  // HALF×4 HEIGHT×4 TOP
  return p;
}

inline Policy Policy::sorted() {
  Policy p;
  // 同上，RULE=mix bench tune：发牌的规律每局随便挑一种。没见过的牌位上不搜索、不用道具，过关率从 31% 提高到 40%
  p.w = {
      3.17, 3.87, -3.02, -6.27, -5.52, 4.13, -2.71, -6.72, 7.17, 5.15, -4.01, -4.31,
      0.971, 4.42, -2.9, -4.98, 2.16, 5.52, -0.292, -5.83, 8.84, 4.65, 1.37, -5.95,
      11.3, 5.83, 9.34, -6.39, 12.8, 3.41, 8.26, -6.19, 12.8, 5.87, 9.03, -3.71,
      -0.251, 3.55, -2.24, -2.6, 2.04, 5.67, 6.3, -6.42, 5.59, 1.65, 1.93, -5.81,
      7.17, 1.88, 8.38, 17.2, -2.25, 0.18, 0.61, 14.3, 8.29, -1.36, 3.62, 12.2,
      9.75, 3.2, 11.4, 18.6, 7.38, 0.426, 9.44, 16.3, 12.5, -0.52, 10.4, 15.8,
      1.96, -0.71, -2.8, -1.78, 1.85, 13.4,  // NEWFREE UNSEEN PEEK×4
      -0.964, -0.86, 1.65, 3.11, 12.3, 30.2, 16.5, 11.8, 1.37};  // HALF×4 HEIGHT×4 TOP
  return p;
}

}  // namespace sheep
