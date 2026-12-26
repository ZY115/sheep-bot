// 看不见的牌怎么发。由 core.hpp 引入，不单独使用。
//
// 每种图案的总数是 3 的倍数，各种图案的组数尽量接近。除此以外，真实关卡也不是随便发的。真机上见过两局（都是 2026-12-25 的第二关，牌位一样、图案不同；
// 其中一局完整还原过），规律一样：大约四成的图案只出现在上面几层，每三张都在同一层；每层凑不满三张剩下的那一两张，和再往下的所有牌，都是另外六成的图案，
// 那里面只是略微扎堆。万一哪天换了规律，退一步只当作“同图案的三张隔得近”；连这个也看不出来，或者洗过牌（State::mixed），就当作完全随机。
// 是不是真机的规律，直接算见过的牌照这种规律发出来有多容易（Seen::real）。知道牌位的话，开局看得见的六七十张就够断定；实机不知道，要拿走二十来张。
// 断定以后还能反推一共有几张牌（tally）：上面那几种图案各有几张，挖过分界线就全知道了，而每种图案差不多一样多。
//
// 看不见的牌怎么猜：先照规律大致发一副，再反复交换，换完更像就换、不像就按概率换（Metropolis），得到一批都说得通的牌，存起来。推演时每次随便拿一副，同一层里再打乱位置。
#pragma once
namespace sheep {

// 断定了的事，下一步接着用。sure：这一局是照真机的规律发牌；groups：由此反推一共有几组牌，slack：可能差几组，0 = 还不知道
// vague：这一步没看出来，groups 还是以前的；kinds：这一关有几种图案，各有多大可能（从 few 种开始），只管这一步
struct Law {
  bool flexible = false;
  bool blindMode = false;
  int nominal = 0;  // 接口给出的图案种数。只用于这次推断，下次按新画面更新。
  bool sure = false; double groups = 0, slack = 0; bool vague = false; int few = 0; std::array<double, 8> kinds{};
  int draw(Rng& r) const { if (!few) return 0; double z = r.real(); int k = 0; while (k < 7 && (z -= kinds[size_t(k)]) > 0) k++; return few + k; }
};

struct Dealer {
  static constexpr int FAR = 7, MOST = 60, NEAR = -1;   // 隔 FAR 层以上都一样；一种图案超过 MOST 张的（小关）不讲究
  static constexpr std::array<float, FAR + 1> COST = {0.f, 1.7f, 2.0f, 3.6f, 4.2f, 5.0f, 5.5f, 6.0f};   // 一组三张最高和最低隔几层
  static constexpr std::array<float, FAR + 1> SAME = {0.f, 3.f, 4.f, 5.f, 5.f, 5.f, 5.f, 5.f};          // 同上，上面那类图案的
  static constexpr float BELOW = 4, ABOVE = 3, LOOSE = 0.3f;   // 上面那类图案到了下面、下面那类图案到了上面，一张罚多少；下面那类图案的 COST 打几折
  struct Heap { int n = 0; std::array<uint8_t, MOST + 1> h; std::array<int16_t, MOST + 1> at; float cost = 0; };   // 一种图案的牌，从高到低：在第几层；是第几张看不见的牌，-1 = 见过的

  // 一种图案的代价：从高到低一张张记，三张一组。split：上面那类图案最低到第几层，这一层本身两类都可以有；NEAR = 不分上下，只看三张隔得近不近。
  // 分上下的话，一种图案算哪一类，看哪类说得通
  struct Bill {
    float near = 0, top = 0, low = 0; uint8_t n = 0, first = 0, from = 0, last = 0;   // 这一组有几张、最高的在第几层、不在上面的里最高的、最低的
    static size_t gap(int a, int b) { return size_t(std::min(FAR, a - b)); }
    void add(int h, int split) {
      if (!n) first = uint8_t(h), from = 0;
      if (h > split) low += ABOVE; else { if (!from) from = uint8_t(h); if (h < split) top += BELOW; }
      last = uint8_t(h); if (++n == 3) close();
    }
    void close() { if (n > 1) { near += COST[gap(first, last)]; top += SAME[gap(first, last)]; if (from) low += LOOSE * COST[gap(from, last)]; } n = 0; }
    float sum(int split) { close(); return split < 0 ? near : std::min(top, low); }
  };

  const Guess& g; Sim::Data base; std::vector<int16_t> hid; std::vector<int> seen; int groups = 0, kinds = MAXT; bool slow = false;
  std::vector<int> lev, cut; std::vector<int8_t> bank; int many = 0;   // hid 从高到低排；lev：各在第几层；cut：每一层从第几张开始；bank：存好的 many 副
  std::vector<double> odds{};
  std::vector<int> profile;
  int horizon = 0;
  std::array<float,MAXT> affinity{};
  // 假定各图案总数只差一组，恰好 extra 种多一组。观察到 v 张后，
  // 两种总数的似然比是 (lo+3) 的 v 项下降阶乘除以 lo 的 v 项下降阶乘。
  // 动态规划按这个比值对所有合法组合加权。假设矛盾时沿用原来的保底分配。
  void stock() {
    const int T = int(seen.size()), lo = 3 * (groups / T), extra = groups % T;
    if (!extra || 3 * groups != int(hid.size()) + std::accumulate(seen.begin(), seen.end(), 0)) return;
    std::vector<double> ratio(size_t(T) * size_t(extra + 1));
    double ways[MAXT + 1] = {1};
    for (int t = T-1; t >= 0; --t) {
      const int v = seen[size_t(t)];
      if (v > lo+3) return;
      const double small = v > lo ? 0. : 1.;
      double large = 1;
      if (small) for (int i = 1; i <= 3; ++i) large *= double(lo+i) / (lo+i-v);
      for (int k = extra; k >= 0; --k) {
        const double w = k ? large * ways[k-1] : 0.;
        ways[k] = small * ways[k] + w;
        if (ways[k] > 0) ratio[size_t(t*(extra+1) + k)] = w / ways[k];
      }
    }
    if (ways[extra] > 0) odds = std::move(ratio);
  }

  Dealer(const Guess& guess, int types, Sim& sim) : g(guess), seen(size_t(guess.count(types)), 0) {
    types = int(seen.size()); const State& s = g.s; const int n = g.b.n; int total = n, need = 0;
    for (int t = 0; t < types; t++) seen[size_t(t)] = s.used[size_t(t)], total += s.used[size_t(t)];
    for (int i = 0; i < n; i++) if (s.type[size_t(i)] == UNKNOWN) hid.push_back(int16_t(i)); else seen[size_t(s.type[size_t(i)])]++;
    for (int t = 0; t < types; t++) need += (seen[size_t(t)] + 2) / 3;
    groups = std::max((total + 2) / 3, need); kinds = types;
    refresh(sim);
  }

  void refresh(Sim& sim) {
    const State& s = g.s;
    std::vector<int8_t> ty(s.type.size());
    for (size_t i = 0; i < ty.size(); i++) ty[i] = int8_t(std::max(0, s.type[i]));
    sim.load(s, ty); base = sim.d;
    std::memset(base.uns, 0, sizeof base.uns); slow = false;
    for (int i : hid) slow |= s.gone[size_t(i)] || base.blk[i] == 0 || i == s.held;
  }

  // 剩下的每种图案各有几张
  void fillPool(int8_t* pool, int& m, Rng& r) const {
    const int T = int(seen.size()); int need[MAXT], lo[MAXT], sum = 0;
    if (!profile.empty()){
      m=0;
      for(int t=0;t<T;t++)for(int n=profile[t];n>0;n--)pool[m++]=int8_t(t);
      return;
    }
    if (!odds.empty()) {
      const int extra = groups%T;
      int k = extra;
      m = 0;
      for (int t = 0; t < T; ++t) {
        const int more = k && r.real() < odds[size_t(t*(extra+1) + k)];
        k -= more;
        const int n = 3 * (groups/T + more) - seen[size_t(t)];
        for (int j = 0; j < n; ++j) pool[m++] = int8_t(t);
      }
      return;
    }
    for (int t = 0; t < T; t++) { lo[t] = (seen[size_t(t)] + 2) / 3; need[t] = std::max(lo[t], groups / T); sum += need[t]; }
    while (sum != groups) {   // 多了就从有余量且最多的图案里减，少了就给最少的加；同样多时随机
      int pick = -1, ties = 0; const bool more = sum < groups;
      for (int t = 0; t < T; t++) { if (!more && need[t] <= lo[t]) continue; if (pick < 0 || (more ? need[t] < need[pick] : need[t] > need[pick])) pick = t, ties = 1; else if (need[t] == need[pick] && r.below(++ties) == 0) pick = t; }
      if (pick < 0) break;
      need[pick] += more ? 1 : -1; sum += more ? 1 : -1;
    }
    m = 0; const int n = int(hid.size());
    for (int t = 0; t < T; t++) for (int k = 3 * need[t] - seen[size_t(t)]; k > 0 && m < MAXN; k--) pool[m++] = int8_t(t);
    while (m < n) pool[m++] = int8_t(r.below(T));
  }

  // 和一张张记（Bill）的结果逐位相同：先数出在分界线以上、以下的各有几张，再一组一组加
  static float cost(const uint8_t* h, int n, int split) {
    auto gap = [&](int a, int b) { return size_t(std::min(FAR, int(h[a]) - int(h[b]))); };
    if (split == -2) {
      float value = 0;
      for (int k = 0; k+2 < n; k+=3) {
        const int u = h[k]-h[k+1], v = h[k+1]-h[k+2];
        const float e = float(u*u+v*v+u*v)/12.f;
        value += std::min(e, 6.f);
      }
      return value;
    }
    if (split < 0) { float near = 0; int k = 0; for (; k + 3 <= n; k += 3) near += COST[gap(k, k + 2)]; if (n - k == 2) near += COST[gap(k, k + 1)]; return near; }
    int above = 0, under = n; while (above < n && h[above] > split) above++;
    int in = above; while (in < n && h[in] == split) in++;
    under = n - in; float top = BELOW * float(under), low = ABOVE * float(above);
    for (int k = 0; k + 1 < n; k += 3) { const int last = std::min(k + 2, n - 1); top += SAME[gap(k, last)]; if (last >= above) low += LOOSE * COST[gap(std::max(k, above), last)]; }
    return std::min(top, low);
  }
  static float worth(const Heap& q, int split) { return cost(q.h.data(), q.n, split); }
  static void add(Heap& q, int h, int at) { int k = q.n++; for (; k > 0 && q.h[size_t(k - 1)] < h; k--) q.h[size_t(k)] = q.h[size_t(k - 1)], q.at[size_t(k)] = q.at[size_t(k - 1)]; q.h[size_t(k)] = uint8_t(h); q.at[size_t(k)] = int16_t(at); }
  // 把第 from 张看不见的牌换成第 to 张（在第 h 层）：它原来排第几（p）、换完排第几（返回值）。只挪高度，抄到 t 里
  static int slide(const Heap& q, int p, int h, uint8_t* t) {
    std::memcpy(t, q.h.data(), sizeof q.h);
    if (h < t[p]) { for (; p + 1 < q.n && t[p + 1] >= h; p++) t[p] = t[p + 1]; } else for (; p > 0 && t[p - 1] < h; p--) t[p] = t[p - 1];
    t[p] = uint8_t(h); return p;
  }
  static int find(const Heap& q, int from) { int p = 0; while (q.at[size_t(p)] != from) p++; return p; }
  static void put(Heap& q, int p, int to, int at, const uint8_t* t, float cost) {   // 真的换：第 p 张挪到第 to 个位置
    for (; p < to; p++) q.at[size_t(p)] = q.at[size_t(p + 1)];
    for (; p > to; p--) q.at[size_t(p)] = q.at[size_t(p - 1)];
    q.at[size_t(p)] = int16_t(at); std::memcpy(q.h.data(), t, sizeof q.h); q.cost = cost;
  }

  // 见过的牌，按图案分好。不知道原来在哪一层的，当作在最上面（high：至少有这么高）。哪种图案多得放不下（小关），就返回空的
  struct Axis {
    int x, y;
    const uint8_t* rank = nullptr;
    int operator()(const Pos& p, int h) const {
      if (rank) return rank[std::clamp(h+32+int(std::round(double(x*(p.x-28)+y*(p.y-36))/16)),1,250)];
      if (!x && !y) return h;
      const int tilt = x*(p.x-28) + y*(p.y-36);
      return std::clamp(h + 32 + int(std::round(double(tilt)/16)), 1, 250);
    }
  };
  static std::vector<Heap> known(const Guess& g, int T, int high = 0, Axis axis = {0,0,nullptr}) {
    std::vector<Heap> heap(static_cast<size_t>(T)); std::array<int, MAXT> rest = g.s.used, all = rest;
    for (int t : g.s.type) if (t != UNKNOWN) all[size_t(t)]++;
    for (int k : all) if (k > MOST) return {};
    for (size_t i = 0; i < g.s.type.size(); ++i) if (g.s.type[i] != UNKNOWN) {
      const int h = axis(g.b.pos[i], g.b.height[i]);
      add(heap[size_t(g.s.type[i])], h, -1); high = std::max(high, h);
    }
    for (size_t j = 0; j < g.past.size(); ++j) {
      const auto& q = g.past[j];
      if (q[0] < 0 || q[0] >= T || rest[size_t(q[0])] <= 0) continue;
      const int h = (j < g.pastAt.size()) ? axis(g.pastAt[j], q[1]) : q[1];
      add(heap[size_t(q[0])], h, -1); rest[size_t(q[0])]--; high = std::max(high, h);
    }
    for (int t = 0; t < T; t++) for (; rest[size_t(t)] > 0; rest[size_t(t)]--) add(heap[size_t(t)], high, -1);
    return heap;
  }

  // 上面那类图案可能到哪一层为止：每层能放下几组就放几组，放到大约四成的牌为止。见过的都是四成，万一不是，也留一点余地。
  // size[h] = 第 h 层有几张；返回（层，多像，那时上面放了几张，占几成，不留余地的话有多像）
  struct Line { int h; float lean, much, part, strict; };
  static std::vector<Line> lines(const std::vector<int>& size) {
    int all = 0; float sum = 0; for (int k : size) all += k;
    std::vector<Line> out;
    for (int h = int(size.size()) - 1; h > 0 && sum < 0.8f * float(all); h--) if (const float k = float(size[size_t(h)] / 3 * 3); size[size_t(h)]) {
      const float part = (sum + k / 2) / float(all), z = (part - 0.4f) / 0.05f, w = (part - 0.4f) / 0.15f;
      if (w > -2) out.push_back({h, std::log((0.9f * std::exp(-z * z / 2) + 0.033f * std::exp(-w * w / 2)) / 0.933f), sum + k / 2, part, z > -3 && sum < 0.55f * float(all) ? -z * z / 2 : -1e9f}); sum += k;
    }
    return out;
  }

  // 见过的一批牌，按层从高到低排好。cost：现在的代价；chaos：图案随便打乱 rounds 遍的平均代价
  struct Seen {
    std::vector<uint8_t> high, kind;
    void add(int h, int t) { high.push_back(uint8_t(std::clamp(h, 1, 250))); kind.push_back(uint8_t(t)); }
    void sort() {   // 计数排序
      const size_t n = high.size(); std::array<int, 257> at{}; for (uint8_t h : high) at[size_t(256 - h)]++;
      for (size_t k = 1; k < at.size(); k++) at[k] += at[k - 1];
      std::vector<uint8_t> hs(n), ts(n); for (size_t i = 0; i < n; i++) { const size_t k = size_t(at[size_t(255 - high[i])]++); hs[k] = high[i]; ts[k] = kind[i]; }
      high.swap(hs); kind.swap(ts);
    }
    float cost() const { std::array<Bill, MAXT> b{}; for (size_t i = 0; i < high.size(); i++) b[kind[i]].add(high[i], NEAR); float e = 0; for (auto& q : b) e += q.sum(NEAR); return e; }
    float chaos(int rounds, Rng& r) const {
      Seen s = *this; float sum = 0;
      for (int k = 0; k < rounds; k++) { for (size_t i = s.kind.size(); i > 1; i--) std::swap(s.kind[i - 1], s.kind[size_t(r.below(int(i)))]); sum += s.cost() / float(rounds); }
      return sum;
    }
    // 照真机的规律发出这样的牌，比完全随机容易多少倍（对数）。size[h] = 第 h 层有几张，T = 有几种图案。
    // 分界线以上，三张三张地用上面那类图案，每一组随便是哪一种；凑不满三张剩下的用下面那类。分界线以下全是下面那类，随便哪一种。
    // 分界线在哪、上面用哪几种都不知道：取最说得通的，再扣掉“有这么多种选法”。上面占几成的牌，就该占几成的图案。
    // 返回的只算见过的那种（四成上下）：是不是真机的规律全看它，放宽了的话，完全随机发的也会显得像。fit 里的留了余地
    struct Way { int split; float like; std::vector<int> who; };          // 一种说法：分界线在哪层、有多像、上面是哪几种图案
    struct Fit { std::vector<float> each; std::vector<Way> ways; };        // each：每条分界线（见 lines）各有多像；ways：说得通的各种说法
    float real(const std::vector<int>& size, int T, Fit* fit = nullptr) const {
      constexpr float STRAY = 0.01f; static const float HALF = std::log(0.5f), NEVER = std::log(STRAY);   // 偶尔有不守规矩的；正好在分界线那一层的，两类各一半
      const size_t m = high.size(); const auto line = lines(size); if (T < 3 || line.empty()) return 0;
      // 每张牌要是在分界线以上：算作上面那类有多可能（up），下面那类呢（down）；first：是新的一组，还要乘上“正好是这一种图案”的可能
      std::vector<float> up(m), down(m); std::vector<char> first(m); const float usual = 0.4f * float(T);
      for (size_t i = 0, end = 0; i < m;) {
        while (end < m && high[end] == high[i]) end++;
        const int n = std::max(int(end - i), high[i] < size.size() ? size[high[i]] : 0), three = n / 3 * 3; std::array<int, MAXT> same{};
        for (; i < end; i++) {
          const int k = same[kind[i]]++, rest = 3 - k % 3; first[i] = rest == 3; down[i] = std::log((float(n % 3) + 0.3f) / float(n));
          up[i] = first[i] ? std::log((float(three) + STRAY) / float(n)) : std::log((float(rest) + float(std::max(0, three - 3)) / usual) / float(std::max(1, n - k)));
        }
      }
      float best = -1e30f, proof = best; int count = 0;
      for (auto& q : line) {
        count += q.strict > -1e8f; float mine = -1e30f; const float share = q.part * float(T);
        std::array<float, MAXT> top{}, low{}; std::array<int, MAXT> one{}, all{};   // 每种图案算作上面那类、下面那类各有多可能；one、all：各要乘几次“正好是这一种图案”
        for (size_t i = 0; i < m; i++) {
          const size_t t = kind[i]; const bool on = high[i] == q.h; all[t]++;
          if (high[i] < q.h) top[t] += NEVER, one[t]++; else top[t] += up[i] + (on ? HALF : 0), one[t] += first[i], low[t] += on ? HALF : down[i];
        }
        for (int u = std::max(1, std::min(int(share), int(usual)) - 2); u <= std::min(T - 1, std::max(int(share), int(usual)) + 2); u++) {   // 上面用 u 种：挑最像的 u 种
          const float a = std::log(float(u)), b = std::log(float(T - u)), z = float(u) - share, zu = float(u) - usual; std::array<float, MAXT> gain{};
          float sum = -std::lgamma(float(T + 1)) + std::lgamma(float(u + 1)) + std::lgamma(float(T - u + 1));
          for (size_t t = 0; t < size_t(T); t++) { const float x = low[t] - float(all[t]) * b; sum += x; gain[t] = top[t] - float(one[t]) * a - x; }
          const auto raw = gain; std::partial_sort(gain.begin(), gain.begin() + u, gain.begin() + T, std::greater<float>()); for (int k = 0; k < u; k++) sum += gain[size_t(k)];
          if (std::abs(u - int(usual)) <= 2) proof = std::max(proof, sum + q.strict - zu * zu / 2);
          if (std::abs(u - int(share)) > 2) continue;
          sum += q.lean - z * z / 2; mine = std::max(mine, sum); best = std::max(best, sum); if (!fit || sum < best - 7) continue;
          auto& w = fit->ways.emplace_back(Way{q.h, sum, {}}); for (int t = 0; t < T; t++) if (raw[size_t(t)] >= gain[size_t(u - 1)] && int(w.who.size()) < u) w.who.push_back(t);
        }
        if (fit) fit->each.push_back(mine);
      }
      return proof + float(m) * std::log(float(T)) - std::log(float(std::max(1, count)));
    }
  };

  // 照这种牌位，见过的牌各在第几层；太少、看不出来的就返回空的
  static Seen seenIn(const Guess& g, int T) {
    Seen s; const auto heap = known(g, T); for (size_t t = 0; t < heap.size(); t++) for (int k = 0; k < heap[t].n; k++) s.add(heap[t].h[size_t(k)], int(t));
    if (s.kind.size() < 30) return {};
    s.sort(); return s;
  }
  // 三张隔得有多不近：现在的代价，除以把图案随便打乱以后的代价。完全随机发的差不多是 1，隔得近的 0.6 左右
  static float mess(const Seen& s, Rng& r) { const float all = s.chaos(16, r); return all > 0 ? s.cost() / all : 0; }
  static std::vector<int> sizes(const Guess& g) {   // 每一层有几张，拿走的也算
    std::vector<int> size; auto count = [&](int h) { if (h >= int(size.size())) size.resize(size_t(h) + 1); size[size_t(h)]++; };
    for (int i = 0; i < g.b.n; i++) count(g.b.height[size_t(i)]);
    for (auto& q : g.past) count(q[1]);
    return size;
  }

  // 反推一共有几组牌：分界线以上的差不多都见过了，上面那几种图案各有几组也就知道了，而每种图案的组数差不多一样多。
  // 分界线在哪、哪几种在上面都说不准，所以把说得通的说法各算一遍，按有多像合起来。size、fit 是照这种牌位量出来的
  struct Tally { double sum = 0, mean = 0, square = 0, blank = 0; };   // 总的分量、组数的（加权）和、平方和；blank：看不出来的分量
  static Tally tally(const Guess& g, const std::vector<int>& size, int T, const Seen::Fit& fit) {
    std::array<int, MAXT> met = g.s.used; std::vector<double> hid(size.size() + 1, 0), low = hid; Tally out;   // hid[h]：第 h 层看不见的牌里，上面那类该有几张；low[h]：第 h 层见过几张
    for (int i = 0; i < g.b.n; i++) { const int t = g.s.type[size_t(i)]; const size_t h = size_t(g.b.height[size_t(i)]); if (t != UNKNOWN) met[size_t(t)]++, low[h]++; else hid[h] += double(size[h] / 3 * 3) / size[h]; }
    for (auto& q : g.past) low[size_t(q[1])]++;
    float best = -1e30f; for (auto& w : fit.ways) best = std::max(best, w.like);
    for (auto& w : fit.ways) if (const int u = int(w.who.size()); w.like > best - 7 && u < T) {
      double more = hid[size_t(w.split)] / 2, below = 0, lack = 0, sum = 0, need = 0; for (size_t h = 0; h < hid.size(); h++) if (int(h) > w.split) more += hid[h]; else if (int(h) < w.split) below += low[h];
      std::array<int, MAXT> z{}; int top = 0, rest = 0; for (int t = 0; t < T; t++) z[size_t(t)] = (met[size_t(t)] + 2) / 3;
      for (int t : w.who) top = std::max(top, z[size_t(t)]), sum += z[size_t(t)], lack += z[size_t(t)] * 3 - met[size_t(t)], z[size_t(t)] = -z[size_t(t)];
      for (int t = 0; t < T; t++) if (z[size_t(t)] < 0) need += std::max(0, top - 1 + z[size_t(t)]); else rest = std::max(rest, z[size_t(t)]);
      more = std::max(0., more - lack) / 3; const double each = (sum + more) / u, var = 0.3 + 0.4 * more + 0.03 * more * more, miss = std::max({0., need - more, u * (rest - 1 - each)}), part = each - std::floor(each), wide = double(T) / u;
      const double n = T * each, far = (3 * n - 276) / 50, x = std::exp(double(w.like - best) - miss * miss / (2 * var) - far * far / 2);   // 每种图案的组数至多差一组：差得多了，多半是认错了哪几种在上面，或者分界线还要低
      if (below < 12 || more > 10) { out.blank += x; continue; }   // 分界线上下都见过一些，才说得准
      const double dev = wide * wide * (u * std::max(0.08, part * (1 - part)) * (T - u) / (T - 1) + var); out.sum += x; out.mean += x * n; out.square += x * (n * n + dev);
    }
    return out;
  }

  // 编 copies 副说得通的牌存起来。sure：这一局有多像照规律发的；real：是不是真机的规律（都来自 tree.hpp 的 neat）。完全不像，或者看不见的牌太少，就不用了
  void study(int copies, float sure, bool real, Rng& r, Axis axis = {0,0,nullptr}) {
    const int n = int(hid.size()), T = int(seen.size()); if (n < 6 || T < 2 || g.s.mixed || copies <= 0 || sure <= 0) return;
    int8_t pool[MAXN * 2]; int m; fillPool(pool, m, r); if (m != n) return;   // 张数对不上（见过的太多）：没法讲究
    std::array<int, MAXT> all{}; for (int t = 0; t < T; t++) all[size_t(t)] = seen[size_t(t)]; for (int k = 0; k < n; k++) all[size_t(pool[k])]++;
    for (int k : all) if (k > MOST) return;
    auto level = [&](int x) { return axis(g.b.pos[size_t(x)], g.b.height[size_t(x)]); };
    // 每张暗牌的层高只计算一次。按层稳定分桶，层内仍保留原来的顺序。
    int height[MAXN], high=0;
    int at[MAXN+2]={};
    for (int k=0;k<n;++k) {
      int h=height[k]=level(hid[size_t(k)]);
      ++at[h]; high=std::max(high,h);
    }
    std::vector<int16_t> sorted(size_t(n),0);
    lev.clear(); cut.clear(); lev.reserve(size_t(n));
    for(int h=high;h>=0;--h) if(at[h]){
      int start=int(lev.size());
      cut.push_back(start);
      lev.insert(lev.end(),size_t(at[h]),h);
      at[h]=start;
    }
    for(int k=0;k<n;++k) sorted[size_t(at[height[k]]++)]=hid[size_t(k)];
    hid.swap(sorted);
    cut.push_back(n);

    std::vector<Heap> heap = known(g, T, lev[0], axis); int split = axis.rank ? -2 : NEAR; size_t on = 0; std::vector<Line> line;
    std::vector<char> top(size_t(T), 0); double edge = 0;   // 照真机的规律：哪些图案在上面；看不见的牌里前几张在上面
    if (real) line = lines(sizes(g));
    if (!line.empty()) {   // 先照见过的牌抽一条分界线，再挑最像在上面的几种图案，放到够为止
      std::vector<double> w; double best = -1e300, sum = 0; Seen::Fit fit; if (const Seen s = seenIn(g, T); !s.kind.empty()) s.real(sizes(g), T, &fit);
      for (size_t k = 0; k < line.size(); k++) best = std::max(best, w.emplace_back(double(sure) * double(fit.each.size() == line.size() ? fit.each[k] : line[k].lean)));
      for (auto& x : w) sum += x = std::exp(x - best);
      double z = r.real() * sum; while (on + 1 < w.size() && (z -= w[on]) > 0) on++;
      split = line[on].h; std::vector<std::pair<double, int>> order;
      for (int t = 0; t < T; t++) { Bill b; for (int k = 0; k < heap[size_t(t)].n; k++) b.add(heap[size_t(t)].h[size_t(k)], split); b.close(); order.push_back({double(b.low - b.top) + r.real(), t}); }
      std::sort(order.rbegin(), order.rend()); double much = 0; for (auto& [v, t] : order) if (const double k = all[size_t(t)]; much + k / 2 < double(line[on].much)) top[size_t(t)] = 1, much += k;
      edge = double(std::lower_bound(lev.begin(), lev.end(), split, std::greater<int>()) - lev.begin());
    }

    if (horizon) {
      edge=double(std::count_if(lev.begin(),lev.end(),[&](int h){return h>=horizon;}));
      for (int t=0;t<T;t++)top[size_t(t)]=affinity[t]>0;
    }
    // 大致发一副：没凑齐的先在附近补齐，其余三张三张地放在随便哪里
    std::vector<std::pair<float, int8_t>> order; auto rank = [&](int h) { return float(std::lower_bound(lev.begin(), lev.end(), h, std::greater<int>()) - lev.begin()); };
    for (int t = 0; t < T; t++) {
      const Heap& q = heap[size_t(t)]; int left = all[size_t(t)] - q.n; const int odd = q.n % 3;
      if (odd) for (int k = odd; k < 3 && left; k++, left--) order.push_back({rank(q.h[size_t(q.n - 1)]) + float(r.real()) * 6, int8_t(t)});
      while (left > 0) { const float at = float(line.empty() && !horizon ? r.real() * n : top[size_t(t)] ? r.real() * edge : edge + r.real() * (n - edge)); for (int k = 0; k < 3 && left; k++, left--) order.push_back({at + float(r.real()), int8_t(t)}); }
    }
    std::sort(order.begin(), order.end()); std::vector<int8_t> now(static_cast<size_t>(n));
    for (int k = 0; k < n; k++) now[size_t(k)] = order[size_t(k)].second, add(heap[size_t(now[size_t(k)])], lev[size_t(k)], k);
    for (auto& q : heap) q.cost = worth(q, split);

    // 反复交换。大多换附近的两张，有时换远处的两张，有时把两组整个对调
    Heap x, y;
    auto change = [&](int i, int j) {
      const int a = now[size_t(i)], b = now[size_t(j)]; if (a == b || lev[size_t(i)] == lev[size_t(j)]) return;
      Heap &p = heap[size_t(a)], &q = heap[size_t(b)]; uint8_t hp[MOST + 1], hq[MOST + 1]; const int p0 = find(p, i), q0 = find(q, j), p1 = slide(p, p0, lev[size_t(j)], hp), q1 = slide(q, q0, lev[size_t(i)], hq);
      const float cp = cost(hp, p.n, split), cq = cost(hq, q.n, split);
      float worse = sure * (cp + cq - p.cost - q.cost);
      if(horizon) worse += ((lev[i]>=horizon)-(lev[j]>=horizon))*(affinity[a]-affinity[b]);
      if (worse > 0 && r.real() >= std::exp(-worse)) return;
      put(p, p0, p1, j, hp, cp); put(q, q0, q1, i, hq, cq); now[size_t(i)] = int8_t(b); now[size_t(j)] = int8_t(a);
    };
    auto trade = [&](int a, int b) {
      Heap &p = heap[size_t(a)], &q = heap[size_t(b)]; if (a == b || p.n < 3 || q.n < 3) return;
      const int i = 3 * r.below(p.n / 3), j = 3 * r.below(q.n / 3); for (int k = 0; k < 3; k++) if (p.at[size_t(i + k)] < 0 || q.at[size_t(j + k)] < 0) return;
      // out = u 去掉第 a 组，再并进 v 的第 b 组；两边都是从高到低，一样高的 u 的在前
      auto merge = [](const Heap& u, int a, const Heap& v, int b, Heap& out) {
        int m = 0, e = b; const int end = b + 3; auto from = [&](const Heap& w, int k) { out.h[size_t(m)] = w.h[size_t(k)]; out.at[size_t(m++)] = w.at[size_t(k)]; };
        for (int k = 0; k < u.n; k++) { if (k == a) { k += 2; continue; } while (e < end && v.h[size_t(e)] > u.h[size_t(k)]) from(v, e++); from(u, k); }
        while (e < end) from(v, e++);
        out.n = m;
      };
      merge(p, i, q, j, x); merge(q, j, p, i, y);
      auto whole = [](const Heap& h, const Heap& from, int k) { int at = 0; while (h.at[size_t(at)] != from.at[size_t(k)]) at++; return at % 3 == 0 && h.at[size_t(at + 1)] == from.at[size_t(k + 1)] && h.at[size_t(at + 2)] == from.at[size_t(k + 2)]; };
      if (!whole(x, q, j) || !whole(y, p, i)) return;   // 换过去的三张在那边也得正好是一组，不然换不回来，抽出来的就会偏整齐
      x.cost = worth(x, split); y.cost = worth(y, split); float worse = sure * (x.cost + y.cost - p.cost - q.cost);
      if(horizon)for(int k=0;k<3;k++)
        worse+=((p.h[size_t(i+k)]>=horizon)-(q.h[size_t(j+k)]>=horizon))*(affinity[a]-affinity[b]);
      if (worse > 0 && r.real() >= std::exp(-worse)) return;
      for (int k = 0; k < 3; k++) now[size_t(p.at[size_t(i + k)])] = int8_t(b), now[size_t(q.at[size_t(j + k)])] = int8_t(a);
      p = x; q = y;
    };
    auto stir = [&](int times) {
      for (; times > 0; times--) {
        const int way = r.below(8), i = r.below(n);
        if (way == 0) trade(r.below(T), r.below(T)); else if (way == 1) change(i, r.below(n)); else { const int j = i + 1 + r.below(24); if (j < n) change(i, j); }
      }
    };
    stir(12 * n); bank.resize(size_t(copies) * size_t(n)); many = copies;
    for (int k = 0; k < copies; k++) { stir(2 * n); std::copy(now.begin(), now.end(), bank.begin() + long(k) * n); }
  }

  void deal(Sim& sim, Rng& r) const {
    const int T = int(seen.size()), n = int(hid.size()); int8_t pool[MAXN * 2]; int m;
    auto draw = [&](int k, int end) { const int j = k + int((uint64_t(uint32_t(r.next() >> 32)) * uint64_t(end - k)) >> 32); const int8_t t = pool[j]; pool[j] = pool[k]; pool[k] = t; };
    if (many) { std::memcpy(pool, &bank[size_t(r.below(many)) * size_t(n)], size_t(n)); for (size_t c = 0; c + 1 < cut.size(); c++) for (int k = cut[c]; k < cut[c + 1]; k++) draw(k, cut[c + 1]); }
    else { fillPool(pool, m, r); for (int k = 0; k < n; k++) draw(k, m); }
    if (slow) { std::vector<int8_t> ty(size_t(g.b.n)); for (int i = 0; i < g.b.n; i++) ty[size_t(i)] = int8_t(std::max(0, g.s.type[size_t(i)])); for (int k = 0; k < n; k++) ty[size_t(hid[size_t(k)])] = pool[k]; sim.load(g.s, ty); sim.kinds = T; return; }
    std::memcpy(&sim.d, &base, sizeof base); sim.kinds = T;
    for (int k = 0; k < n; k++) { const int8_t t = pool[k]; sim.d.type[hid[size_t(k)]] = t; sim.d.uns[t]++; }
    for (int t = 0; t < T; t++) sim.tot[t] = seen[size_t(t)] + sim.d.uns[t];
  }
};

}  // namespace sheep
