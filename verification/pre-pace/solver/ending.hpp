// 残局：每张牌都看得见以后，能不能过是有确定答案的，不用抽样去碰。
//
// 一步一步列出所有走得到的局面，重复的只留一个，每一步只留看着最好的 wide 个，从窄到宽试几遍：好走的，窄的一遍就找到了；
// 一个都没丢掉、还是走不完，那就是真的过不了。先不用道具；过不了再允许移出一次、两次。
//
// 局面 = 拿走了哪些牌、槽里有什么、移出了什么。先后不同、拿走的一样，就是同一个局面。两条规矩让局面少很多：
//   某种图案剩下的全都点得了，又放得下：先把它们消掉总不会错（槽只会更空，下面的牌只会露得更多），所以只走这一步；
//   先尝试能消就消，未找到路线时再放宽，见 solve。达到搜索预算时不能断定无解。
#pragma once
#include <algorithm>
#include <unordered_map>
#include <vector>
#include "core.hpp"
namespace sheep {

struct Ending {
  static constexpr int MOST = 128, KINDS = 16, NONE = 1 << 20; using Set = unsigned __int128;
  struct Node { Set left, open; uint64_t cnt, out; uint32_t row; int from; int8_t act; int8_t slot : 4, moves : 4; uint16_t tall; float good; };   // left、open：还在的牌、点得了的牌；cnt、out：每种图案在槽里、移出的有几张，各占 4 位；row：槽里从左到右，各占 4 位；act：最后点的第几张；tall：剩下的牌高度之和

  std::vector<int> id, kind, height; std::vector<Set> above; std::vector<std::vector<int>> under; std::array<Set, KINDS> of{};   // id：在 Board 里是第几张；of：每种图案是哪几张
  Node root{}; bool fits = false, whole = true, every = false;   // fits：能不能用这个办法；whole：有没有丢掉过局面；every：能消的时候，别的走法也试
  std::vector<Node> all; std::vector<uint64_t> met; size_t kept = 0; long looked = 0;

  static bool has(Set s, int i) { return s >> i & 1; }
  static int size(Set s) { return __builtin_popcountll(uint64_t(s)) + __builtin_popcountll(uint64_t(s >> 64)); }
  static int get(uint64_t v, int t) { return int(v >> 4 * t & 15); }

  explicit Ending(const Guess& g) {
    const Board& b = g.b; const State& s = g.s; std::vector<int> at(size_t(b.n), -1); root.from = -1;
    // 槽里每张牌只有 4 位。按仍在场上的图案重新编号，保留外部编号供点回移出牌时使用。
    std::array<int, MAXT> code{}; int active = 0;
    for (int i = 0; i < b.n; i++) if (!s.gone[size_t(i)]) {
      const int t = s.type[size_t(i)];
      if (t < 0 || t >= MAXT || id.size() >= size_t(MOST)) return;
      code[size_t(t)] = 1; at[size_t(i)] = int(id.size()); id.push_back(i); kind.push_back(t); height.push_back(b.height[size_t(i)]);
    }
    for (int t : s.bar) { if (t < 0 || t >= MAXT) return; code[size_t(t)] = 1; }
    for (int t = 0; t < MAXT; t++) if (code[size_t(t)] || s.out[size_t(t)]) {
      if (active >= KINDS || s.out[size_t(t)] < 0 || s.out[size_t(t)] > 12) return;
      code[size_t(t)] = active; external[size_t(active)] = t;
      root.out |= uint64_t(s.out[size_t(t)]) << (4 * active++);
    }
    for (int& t : kind) t = code[size_t(t)];
    above.assign(id.size(), 0); under.resize(id.size());
    for (size_t k = 0; k < id.size(); k++) {
      for (int o : b.above[size_t(id[k])]) if (const int j = at[size_t(o)]; j >= 0) above[k] |= Set(1) << j;
      for (int o : b.under[size_t(id[k])]) if (const int j = at[size_t(o)]; j >= 0) under[k].push_back(j);
      root.tall += uint16_t(b.height[size_t(id[k])]); root.left |= Set(1) << k; of[size_t(kind[k])] |= Set(1) << k; if (!above[k]) root.open |= Set(1) << k;
    }
    if (s.bar.size() >= size_t(CAP)) return;
    for (int old : s.bar) { const int t = code[size_t(old)]; root.cnt += 1ull << 4 * t; root.row |= uint32_t(t) << 4 * root.slot++; }
    root.moves = int8_t(std::min(s.moves, 2) & 3); fits = true;
    static_assert(sizeof(Node) == 64);
  }

  std::array<int, KINDS> external{};

  static void drop(Node& n, int t) {   // 往槽里放一张
    const int c = get(n.cnt, t); int at = 0; while (c && at < n.slot && int(n.row >> 4 * at & 15) != t) at++;
    if (c == 2) { n.row = (n.row & ((1u << 4 * at) - 1)) | uint32_t(uint64_t(n.row) >> 4 * (at + 2) << 4 * at); n.slot -= 2; n.cnt -= 2ull << 4 * t; return; }
    if (!c) at = n.slot;
    const uint32_t low = n.row & ((1u << 4 * at) - 1); n.row = low | uint32_t(t) << 4 * at | uint32_t(uint64_t(n.row) >> 4 * at << 4 * (at + 1)); n.slot++; n.cnt += 1ull << 4 * t;
  }

  uint64_t key(const Node& n) const {
    auto mix = [](uint64_t h, uint64_t v) { h = (h ^ v) * 0xff51afd7ed558ccdull; h ^= h >> 32; return h * 0xc4ceb9fe1a85ec53ull; };
    const uint64_t h = mix(mix(mix(mix(1, uint64_t(n.left)), uint64_t(n.left >> 64)), n.out), n.moves ? uint64_t(n.moves) << 32 | n.row : 0); return h ? h ^ h >> 29 : 1;
  }
  bool fresh(uint64_t h) {   // 没见过就记下
    if (kept * 4 > met.size() * 3) { whole = false; return false; }   // 表满了
    for (size_t k = h & (met.size() - 1);; k = (k + 1) & (met.size() - 1)) { if (met[k] == h) return false; if (!met[k]) { met[k] = h; kept++; return true; } }
  }

  // 看着有多好：剩下的牌越矮越好（先挖高的，不然最后剩几摞高的，下面的都翻不出来）；槽里占着的越少越好，尤其是一时凑不齐的；眼前就能凑齐的图案、点得了的牌越多越好
  float judge(const Node& n) const {
    float v = -0.6f * float(n.tall); for (int t = 0; t < KINDS; t++) if (of[size_t(t)] || get(n.cnt, t) || get(n.out, t)) { const int c = get(n.cnt, t), can = size(n.open & of[size_t(t)]) + get(n.out, t); v -= float(c * (c + can >= 3 ? 2 : 5)); if (c + can >= 3) v += 0.7f; }
    return v + 0.07f * float(size(n.open));
  }

  // 从 all[from] 走一步能到哪里
  template <class F> void grow(int from, F add) {
    const Node n = all[size_t(from)]; looked++;
    auto pick = [&](int t, bool every) {   // 点一张图案是 t 的。every：每一张都试；不然随便一张就行
      if (get(n.out, t)) { Node m = n; m.from = from; m.act = int8_t(-1 - external[size_t(t)]); m.out -= 1ull << 4 * t; drop(m, t); add(m); if (!every) return; }
      for (Set can = n.open & of[size_t(t)]; can; can &= can - 1) {
        const int i = uint64_t(can) ? __builtin_ctzll(uint64_t(can)) : 64 + __builtin_ctzll(uint64_t(can >> 64)); Node m = n; m.from = from; m.act = int8_t(i); m.tall = uint16_t(m.tall - height[size_t(i)]); m.left &= ~(Set(1) << i); m.open &= ~(Set(1) << i);
        for (int u : under[size_t(i)]) if (!(above[size_t(u)] & m.left)) m.open |= Set(1) << u;
        drop(m, t); add(m); if (!every) return;
      }
    };
    bool hit = false;
    for (int t = 0; t < KINDS; t++) if (const Set rest = n.left & of[size_t(t)]; rest || get(n.out, t)) {
      const int c = get(n.cnt, t); if (c == 2 && ((n.open & rest) || get(n.out, t))) hit = true;
      if (!(rest & ~n.open) && n.slot - c + 2 < CAP && (c + size(rest) + get(n.out, t)) % 3 == 0) return pick(t, false);   // 剩下的都点得了，也放得下
    }
    if (!hit && n.slot >= CAP - 1) {   // 走不下去了：移出最左边三张
      if (!n.moves) return;
      Node m = n; m.from = from; m.act = -100; m.moves--; for (int k = 0; k < 3; k++) { const int t = int(n.row >> 4 * k & 15); m.out += 1ull << 4 * t; m.cnt -= 1ull << 4 * t; } m.row >>= 12; m.slot -= 3; add(m); return;
    }
    for (int t = 0; t < KINDS; t++) if (!hit || get(n.cnt, t) == 2 || (every && n.slot < CAP - 1)) pick(t, true);
  }

  // 每一步最多留 wide 个局面，走到底。返回走完时是 all 里的第几个，-1 = 没走完
  int run(int wide, int moves, long limit) {
    const size_t most = std::min(size_t(limit), size_t(wide) * size_t(size(root.left) + 12)); size_t cap = 1 << 12; while (cap < most * 8) cap <<= 1; met.assign(cap, 0); kept = 0; all.clear(); all.push_back(root); all[0].moves = int8_t(moves & 7); whole = true; const long until = looked + limit;
    for (size_t lo = 0, hi = 1; lo < hi;) {
      for (size_t k = lo; k < hi; k++) {
        if (!all[k].left && !all[k].out && !all[k].slot) return int(k);
        if (looked >= until) { whole = false; return -1; }
        grow(int(k), [&](Node& m) { if (fresh(key(m))) m.good = judge(m), all.push_back(m); });
      }
      lo = hi; hi = all.size();
      if (hi - lo > size_t(wide)) { whole = false; std::nth_element(all.begin() + long(lo), all.begin() + long(lo) + wide, all.end(), [](const Node& a, const Node& b) { return a.good > b.good; }); all.resize(hi = lo + size_t(wide)); }
    }
    return -1;
  }

  // 找一条走完的路。返回要点的牌，依次是 Board 里的编号，-1-t = 点回一张移出的 t，NONE = 移出；空 = 没找到。used：要移出几次；limit：最多看几个局面
  std::vector<int> solve(long limit, int& used) {
    used = 0; if (!fits) return {};
    for (int moves = 0; moves <= root.moves; moves++) {
      const long until = looked + limit; every = false;
      for (int wide : {32, 512, 1 << 20, 1 << 20}) if (long rest = until - looked; rest > 0) {
        if (int k = run(wide, moves, rest); k >= 0) { std::vector<int> path; for (; all[size_t(k)].from >= 0; k = all[size_t(k)].from) { const int a = all[size_t(k)].act; path.push_back(a == -100 ? NONE : a < 0 ? a : id[size_t(a)]); } std::reverse(path.begin(), path.end()); used = moves; return path; }
        if (whole && every) break;   // 一个都没丢掉也走不完：真的过不了
        every = whole;               // 能消就先消几乎总是对的，两万多个能过的小残局里只有 34 个例外：这样走不完，才把别的走法也算进来
      }
    }
    return {};
  }
};


// 知道牌位、只差少数图案时，直接找不用道具的稳妥首步。先用三张一组算出缺哪些图案。
// 若缺的张数还容得下一整组未知图案、牌位本身靠猜、或搜索超出预算，就交还给抽样搜索。
// 拿牌时只要有一种走法成功即可；翻开暗牌时每种可能都得成功，之后才可以按图案分开走。
struct HiddenEnding {
  static constexpr int MAX = 30, DARK = 6;
  using Set = uint32_t;
  int n = 0, dark = 0, choices = 0, held = -1, first = Ending::NONE;
  int card[MAX]{}, kind[MAX]{}, shift[MAX]{}, label[DARK]{}, need[MAXT]{}, count[MAXT]{};
  Set above[MAX]{}, all = 0;
  long looked = 0, limit = 0;
  bool exhausted = false;
  std::unordered_map<uint64_t, bool> cache;

  bool solve(const Guess& g, long budget, bool requireFirst) {
    const State& s = g.s;
    if (g.uncertain || budget <= 0 || s.bar.size() >= CAP) return false;
    std::array<int, MAXT> total = s.out;
    std::array<Set, MAXN> place{};
    for (int t : s.bar) { if (++count[t] > 2) return false; ++total[t]; }
    for (int i = 0; i < g.b.n; i++) if (!s.gone[i]) {
      if (n == MAX) return false;
      place[i] = Set(1) << n;
      card[n] = i; kind[n] = s.type[i];
      if (kind[n] == UNKNOWN) {
        if (dark == DARK) return false;
        shift[n] = 3 * dark++;
      } else ++total[kind[n]];
      ++n;
    }
    if (!dark) return false;
    for (int j = 0; j < n; j++) {
      for (int i : g.b.above[card[j]]) above[j] |= place[i];
      // 首步只能建议画面上认得的亮牌。复活后允许先看新画面再继续。
      if (requireFirst && !above[j] && kind[j] == UNKNOWN) return false;
    }
    int missing = 0;
    for (int t = 0; t < MAXT; t++) {
      if (s.out[t] < 0 || s.out[t] > MAX - n) return false;
      for (int k = 0; k < s.out[t]; k++) card[n] = -1-t, kind[n++] = t;
      need[t] = (3 - total[t] % 3) % 3;
      missing += need[t];
      if (missing > dark) return false;
      if (need[t]) label[choices++] = t;
    }
    if (missing != dark) return false;
    held = s.held; all = (Set(1) << n) - 1;
    limit = std::min(50000L, budget);
    cache.reserve(size_t(std::min(1024L, limit)));
    return win(all, 0, int(s.bar.size()));
  }

  bool win(Set left, uint32_t revealed, int slot) {
    if (!left) return slot == 0;
    // 此处不消耗道具。被拿走的牌和已揭晓的图案确定了槽内各图案的余数，不必另存槽的排列。
    const uint64_t key = uint64_t(revealed) << 32 | left;
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (looked >= limit) { exhausted = true; return false; }
    ++looked;
    Set open = 0;
    for (Set cells = left; cells; cells &= cells - 1) {
      const int i = __builtin_ctz(cells);
      if (left & above[i]) continue;
      if (kind[i] == UNKNOWN) {
        // 只假定全露出时能认图案，提早认出来不会让这条策略失效。
        for (int k = 0; k < choices; k++) if (int t = label[k]; need[t]) {
          kind[i] = t; --need[t];
          const bool ok = win(left, revealed | (uint32_t(k+1) << shift[i]), slot);
          ++need[t]; kind[i] = UNKNOWN;
          if (!ok) return false;
        }
        cache.emplace(key, true);
        return true;
      }
      if (held < 0 || left != all || card[i] != held) open |= Set(1) << i;
    }
    // 先试立即消除，也保留暂时不消、先揭开另一张的选择。
    for (int hit = 1; hit >= 0; hit--) {
      if (!hit && slot == CAP - 1) break;
      for (Set cells = open; cells; cells &= cells - 1) {
        const int i = __builtin_ctz(cells), t = kind[i], before = count[t];
        if ((before == 2) != bool(hit)) continue;
        count[t] = hit ? 0 : before + 1;
        const bool ok = win(left ^ (Set(1) << i), revealed, slot + (hit ? -2 : 1));
        count[t] = before;
        if (ok) {
          if (left == all && !revealed) first = card[i];
          cache.emplace(key, true);
          return true;
        }
        if (exhausted) return false;
      }
    }
    cache.emplace(key, false);
    return false;
  }
};


}  // namespace sheep
