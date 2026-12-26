// 离线评测和调参工具。
//   bench stats                                      看模拟关卡的规模
//   bench base  局数 [移出] [洗牌] [撤回]              只用快速策略的胜率，后面三个是各种道具的次数
//   bench tune  秒数                                 调快速策略的权重
//   bench play  局数 推演次数 [移出] [洗牌] [撤回]       完整决策的胜率
//   bench open  局数 推演次数 步数                     只走前几步，再用真实牌位评价走到的局面。比整局的胜率稳得多，适合比较改动
//   bench retry 局数 推演次数 最多打几次                同一个布局输了就重来（图案重新发），见过的位置都记着，看第几次能过
//   bench guess 局数                                 对隐藏牌的推测有多准
// 和实机一样，默认不知道布局、不知道总张数，只凭屏幕上看得见的信息决策。环境变量：
//   KNOW=1       全程知道布局，用来对照；KNOW=a-b 只在第 a 步到第 b 步之前知道
//   GUESSES=n    每一步编几种可能的牌位
//   NET=文件      网络的权重，默认是当前目录下的 net.bin；NET=0 不用网络，叶子用快速策略打到底
//   NT=n         每一步用几个线程想；MILLIS=n 每一步最多想多少毫秒
//   MOST=n       看一次画面最多连着点几张，默认 1；AGAIN= 后面几张各想第一张的多少倍，见 core.hpp 的 Budget
//   SHAPE=文件    改用固定的牌位（每行 x y z，多个文件用逗号隔开，轮流用），只随机图案；每行有第四个数的话，图案也固定
//   DEAL=数字     照真实关卡的套路发牌，数字是打乱的程度（像真的一样大约是 10）；不写就完全随机
//   SURE= BRIM=   翻出新牌以后还没看就接着点的条件；HARD=n 不太稳的时候最多多想几倍，都见 core.hpp 的 Budget
//   POOR=        省着用道具的时候，价值低到多少就不省了，见 core.hpp 的 Budget
//   RULE=名字    换一种发牌规律（levels.hpp 的 deal）：all、seg、noise、two，乱的程度还是看 DEAL；mix = 每局随便挑一种
//   TRACE=1      把每一步的想法都印出来，最好只打一局
//   TYPES= SEED= THREADS=   图案种数、随机种子、线程数；OUT=文件 存下每一局的结果。EXACT=1 把种数告诉求解器，不然和实机一样，至少按 15 种算
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include "guess.hpp"
#include "levels.hpp"
#include "screen.hpp"
#include "tree.hpp"
using namespace sheep;
using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static const Net* NET = nullptr; static int NT = 1, MILLIS = 0;
static double POOR = Budget{}.poor;
static double SURE = Budget{}.sure; static int BRIM = Budget{}.brim;
static int MOST = 1, HARD = 1; static double AGAIN = Budget{}.again;  // 一次最多连点几张；后面几张各想第一张的多少倍
static int THREADS = 8, GUESSES = 32, KNOW0 = 0, KNOW1 = 0;  // 第 KNOW0 步到第 KNOW1 步之前知道布局

template <class F> void parallel(int n, F f) {
  std::atomic<int> next{0}; std::vector<std::thread> th;
  for (int t = 0; t < THREADS; t++) th.emplace_back([&] { for (int i; (i = next++) < n;) f(i); });
  for (auto& t : th) t.join();
}

struct Score { double win = 0, lack = 0, value = 0; };  // 胜率、平均差几个道具、折算价值
static Score baseline(const std::vector<Level>& Ls, const Policy& p, int moves, int shuffles, int undos = 0) {
  std::vector<Score> out(Ls.size());
  parallel(int(Ls.size()), [&](int g) {
    auto& L = Ls[g]; State s = fresh(L); s.moves = moves; s.shuffles = shuffles; s.undos = undos; look(L, s); Sim sim(L.b, p); sim.salt = g + 1;
    std::vector<int8_t> ty(L.type.begin(), L.type.end());
    sim.load(s, ty); int lack = sim.playout(8);
    out[g] = {double(lack == 0), double(lack), std::pow(0.5, lack)};
  });
  Score m; for (auto& o : out) { m.win += o.win; m.lack += o.lack; m.value += o.value; }
  m.win /= Ls.size(); m.lack /= Ls.size(); m.value /= Ls.size(); return m;
}

static std::vector<Level> levels(int n, uint64_t seed) {
  std::vector<Level> v(n);
  int types = getenv("TYPES") ? atoi(getenv("TYPES")) : 15;
  std::vector<Level> fixed;
  if (const char* f = getenv("SHAPE")) {  // 固定形状（每行 x y z，多个文件用逗号隔开，轮流用），只随机图案
    std::string all = f; for (size_t at = 0; at <= all.size();) {
      size_t to = std::min(all.find(',', at), all.size()); std::string one = all.substr(at, to - at); at = to + 1;
      FILE* fp = fopen(one.c_str(), "r"); if (!fp) { perror(one.c_str()); exit(1); }
      Level L; char row[200]; for (Pos q; fgets(row, sizeof row, fp);) { int k = -1; const int got = sscanf(row, "%d %d %d %d", &q.x, &q.y, &q.z, &k); if (got < 3) continue; L.b.pos.push_back(q); if (got == 4) L.type.push_back(k); }
      fclose(fp); L.b.build(); L.types = types; fixed.push_back(L);
    }
  }
  parallel(n, [&](int i) { Rng r(seed + i); v[i] = fixed.empty() ? makeLevel(r, types) : fixed[i % fixed.size()]; if (v[i].type.empty() || int(v[i].type.size()) != v[i].b.n) deal(v[i], r); });
  return v;
}

// stop：走到第几步就停下，评价当时的局面。memo：见过的位置记到这里；给了它，走不下去就算输，不再接着打
struct Game { int lack = 0; double ms = 0; int steps = 0; double score = 0; int looks = 0, used = 0; };
static Game play(Level L, int rollouts, const std::array<int, ITEMS>& items, uint64_t seed, int stop = 1 << 20, std::vector<char>* memo = nullptr) {
  State s = fresh(L); s.moves = items[MOVE]; s.shuffles = items[SHUFFLE]; s.undos = items[UNDO]; Game g;
  Budget bud; bud.rollouts = rollouts; bud.threads = NT; bud.millis = MILLIS; bud.most = MOST; bud.again = AGAIN; bud.sure = SURE; bud.brim = BRIM; bud.hard = HARD; bud.poor = POOR;
  int left = L.b.n, out = 0; Rng r(seed); std::vector<Tower> mind; Law law;
  while (left || out) {
    if (g.steps >= stop) {  // 只评开局：之后布局全知道、图案仍然不知道，用快速策略打很多遍取平均
      look(L, s); Guess all{L.b, s, {}, {}}; const Policy tuned = Policy::tuned(); Sim sim(all.b, tuned); Dealer table(all, L.types, sim); Rng q(seed + 5); double sum = 0; const int N = 1500;
      for (int k = 0; k < N; k++) { table.deal(sim, q); sim.salt = q.next(); sum += sim.playout(12); }
      g.score = g.lack + sum / N; return g;
    }
    look(L, s); bud.seed = seed * 7919 + g.steps;
    auto t0 = Clock::now();
    std::vector<int> id; std::vector<Guess> gs; const bool know = g.steps >= KNOW0 && g.steps < KNOW1;
    std::unique_ptr<Muse> muse; const View v = screen(L, s, id, memo); if (!know) muse = std::make_unique<Muse>(v, bud.seed, NT, &mind, law);
    auto many = [&](const Law& now) {
      if (!know) return (*muse)(GUESSES, now);
      // 结构完全猜对：眼前的牌在前，真的藏着的牌在后，其余和 compose 一样
      Guess g; State& t = g.s; t.bar = s.bar; t.out = s.out; t.moves = s.moves; t.shuffles = s.shuffles; t.undos = s.undos; t.held = v.held; t.mixed = s.mixed; g.lit = v.lit; std::vector<char> in(size_t(L.b.n), 0);
      for (int k = 0; k < MAXT; k++) t.used[size_t(k)] = v.cleared[size_t(k)] + v.out[size_t(k)]; for (int k : s.bar) t.used[size_t(k)]++;
      for (int i : id) in[size_t(i)] = 1, g.b.pos.push_back(L.b.pos[size_t(i)]), t.type.push_back(s.type[size_t(i)]);
      for (int i = 0; i < L.b.n; i++) if (!s.gone[size_t(i)] && !in[size_t(i)]) g.b.pos.push_back(L.b.pos[size_t(i)]), t.type.push_back(UNKNOWN);
      if (s.last >= 0) g.b.pos.push_back(L.b.pos[size_t(s.last)]), t.type.push_back(L.type[size_t(s.last)]), t.used[size_t(L.type[size_t(s.last)])]--;
      g.b.build(); t.gone.assign(size_t(g.b.n), 0); if (s.last >= 0) t.gone[size_t(t.last = g.b.n - 1)] = 1;
      if (!s.mixed) for (int i = 0; i < L.b.n; i++) if (s.gone[size_t(i)] && i != s.last) g.past.push_back({L.type[size_t(i)], L.b.height[size_t(i)]});
      return std::vector<Guess>(size_t(GUESSES), g);
    };
    static const bool EXACT = getenv("EXACT"); int types = EXACT ? L.types : 15;   // 和 world.py 一样：见过几种算几种，但至少按 15 种算
    for (int i = 0; i < L.b.n; i++) if (s.gone[size_t(i)] || s.type[size_t(i)] != UNKNOWN) types = std::max(types, L.type[size_t(i)] + 1);
    const Plan plan = think([&](const Law& now) { gs = many(now); return gs; }, types, NET, bud, law); auto& c = plan.c; g.looks++;
    std::vector<int> line = plan.line; for (int& i : line) if (i >= 0) i = id[size_t(i)];
    static const bool trace = getenv("TRACE");
    if (trace) {   // 每一步：真实还剩几张、各种猜法以为还剩几张、多少种猜法套得上塔、有没有规律、前几名
      double sum = 0; int lo = 1 << 20, hi = 0, fits = 0; for (auto& q : gs) sum += q.b.n, lo = std::min(lo, q.b.n), hi = std::max(hi, q.b.n); if (muse) for (auto& t : muse->crowd) fits += t.tall > Muse::STRANGE;
      printf("步 %3d 剩 %3d 猜 %.0f(%d~%d) 反推 %.0f±%.0f 套路 %d/%d 规律 %.2f%s 槽", g.steps, left, sum / double(gs.size()), lo, hi, law.groups > 0 ? 3 * law.groups - (L.b.n - left) : 0, 3 * law.slack, fits, muse ? int(muse->crowd.size()) : 0, plan.neat, plan.real ? "真" : ""); for (int t : s.bar) printf(" %d", t);
      printf(" |"); int q = 0; for (auto& x : c) if (q++ < 4) printf(" %s高%d 图%d v%.3f n%d;", x.tile < 0 ? "移出" : "", x.tile < 0 ? 0 : gs[0].b.height[size_t(x.tile)], kindOf(gs[0].s, x.tile), x.value, x.runs); printf(" 已用 %d 差 %d\n", g.used, g.lack);
    }
    // 和 player.py 一样：移出用过以后剩下的那次是复活，不一定拿得到，价值打个折再比
    auto worth = [&](int a) { return plan.item[size_t(a)] * (a == MOVE && s.moves == 1 && items[MOVE] > 1 ? 0.7 : 1); };
    int use = -1; for (int a : {UNDO, MOVE, SHUFFLE}) if (plan.item[size_t(a)] >= 0 && (use < 0 || worth(a) > worth(use))) use = a;
    g.ms += secs(t0) * 1000;
    if (c.empty()) {
      g.used += use >= 0;
      if (use == UNDO) { s = after({L.b, s, {}, {}}, UNDO).s; left++; continue; }
      if (use == MOVE) { s = after({L.b, s, {}, {}}, MOVE).s; out += 3; continue; }
      if (use == SHUFFLE) {
        s.shuffles--; s.held = -1; s.mixed = true; std::vector<int> id; for (int i = 0; i < L.b.n; i++) if (!s.gone[i]) { id.push_back(i); s.type[i] = UNKNOWN; }
        for (int k = int(id.size()) - 1; k > 0; k--) std::swap(L.type[id[k]], L.type[id[r.below(k + 1)]]);
        continue;
      }
      if (memo) { for (int i = 0; i < L.b.n; i++) if (s.gone[i] || s.type[i] != UNKNOWN) (*memo)[size_t(i)] = 1; g.lack = 1; g.score = left; return g; }
      if (++g.lack > 12) break;  // 道具用完了：记一笔，再当作移出一次，看还差几个道具能打通
      s.moves++; continue;
    }
    if (trace && muse && muse->site.plain) {   // 没有大片的关卡：每一块真实有几层高、各种猜法以为有几层
      const Site& k = muse->site; std::vector<int> who = id; for (int i = 0; i < L.b.n; i++) if (s.gone[size_t(i)]) who.push_back(i);
      Stacks truth; for (size_t i = 0; i < k.block.size(); i++) if (const int b = k.block[i]; b >= 0) truth.tall[size_t(b)] = std::max(truth.tall[size_t(b)], L.b.height[size_t(who[i])] + k.depth(int(i)) - 1);
      k.weigh(truth); double top = -1e9, mean = 0; for (auto& q : muse->stacks) top = std::max(top, q.gain), mean += q.gain / double(muse->stacks.size());
      printf("    真实的高矮说得通 %.1f，猜法里平均 %.1f 最好 %.1f", truth.gain, mean, top);
      for (size_t b = 0; b < k.blocks.size(); b++) {
        std::vector<int> v; int low = 0; for (auto& q : muse->stacks) q.low[b] ? void(low++) : v.push_back(q.tall[b]); std::sort(v.begin(), v.end()); const auto at = [&](double f) { return v.empty() ? 0 : v[size_t(f * double(v.size() - 1))]; };
        printf(" |(%.0f,%.0f)见%d层%d张 真%d猜%d(%d~%d)矮%d%%", k.blocks[b].x, k.blocks[b].y, k.blocks[b].deep, k.blocks[b].n, truth.tall[b], at(0.5), at(0.1), at(0.9), low * 100 / 128);
      }
      printf("\n");
    }
    if (trace) { printf("    点"); for (int i : line) if (i >= 0) printf(" (%d,%d)真高%d图%d", L.b.pos[size_t(i)].x, L.b.pos[size_t(i)].y, L.b.height[size_t(i)], L.type[size_t(i)]); else printf(" 移出的%d", -1 - i); printf("\n"); }
    for (int i : line) {   // 后面几张是没再看画面就接着点的：点不了的话就停下来重新看
      const int t = i < 0 ? -1 - i : L.type[i]; if (g.steps >= stop || (i >= 0 && L.b.visible(i, s.gone) < 1)) break;
      if (i < 0) { s.out[t]--; out--; } else { s.gone[i] = 1; left--; }
      int n = int(s.bar.size()); s.bar.push_back(0); s.last = insertBar(s.bar.data(), n, t) || i < 0 ? -1 : i; s.held = -1; s.bar.resize(n); g.steps++;
    }
  }
  return g;
}

// 推测得准不准：用快速策略走一局，走到几个固定的时候停下来编 32 种牌位，按位置和真的比。盲堆不算，它的张数是数出来的
static void accuracy(int games, uint64_t seed0, const Policy& p) {
  constexpr std::array<int, 10> AT = {15, 30, 45, 60, 75, 90, 105, 120, 150, 180}; constexpr int MANY = 32;
  using Heap = std::map<std::pair<int, int>, int>; struct Mark { double right = 0, extra = 0, off = 0, ms = 0, lean = 0; int n = 0, sure = 0; };
  auto Ls = levels(games, seed0); std::array<Mark, AT.size()> sum; std::mutex mu;
  parallel(games, [&](int g) {
    Level& L = Ls[size_t(g)]; const Board& b = L.b; State s = fresh(L); s.moves = 2; Sim sim(b, p); std::vector<int8_t> ty(L.type.begin(), L.type.end()); Rng r{uint64_t(g)}; int lack = 0, step = 0;
    look(L, s); sim.load(s, ty); std::vector<Tower> mind; Law law; std::vector<int> id;
    auto pile = [&](int i) { auto next = [&](int j) { return std::abs(b.pos[j].x - b.pos[i].x) + std::abs(b.pos[j].y - b.pos[i].y) == 1; }; return std::any_of(b.under[i].begin(), b.under[i].end(), next) || std::any_of(b.above[i].begin(), b.above[i].end(), next); };
    auto now = [&](int many) { State t = s; t.bar.clear(); t.out.fill(0); const uint64_t seed = uint64_t(g * 1000 + step); Muse muse(screen(L, t, id), seed, NT, &mind, law); double tidy; bool real; return imagine([&](const Law& now) { return muse(many, now); }, L.types, seed, law, tidy, real); };
    for (size_t k = 0; k < AT.size(); k++) {
      while (sim.d.left && step < AT[k]) {
        float best = -1e30f; int pick = 0; bool any = false; sim.scores([&](int i, float sc) { sc += float(r.real()) * 6; if (sc > best) best = sc, pick = i, any = true; });
        if (!any) return;
        if (best < -500) { sim.rescue(lack); continue; }
        sim.step(pick); if (pick < 0) continue;
        s.gone[size_t(pick)] = 1; look(L, s); if (++step < AT[k] && (AT[k] - step) % 3 == 0) now(1);
      }
      const auto t0 = Clock::now(); auto gs = now(MANY); const double ms = 1000 * secs(t0); Heap real; int all = 0;
      for (int i = 0; i < b.n; i++) if (!s.gone[size_t(i)] && s.type[size_t(i)] == UNKNOWN && !pile(i)) real[{b.pos[i].x, b.pos[i].y}]++, all++;
      if (!all) return;
      Mark m; const View v = screen(L, s, id); int sure = int(id.size()); for (int n : v.pile) sure += std::max(0, n);
      const int dx = b.pos[id[0]].x - gs[0].b.pos[0].x, dy = b.pos[id[0]].y - gs[0].b.pos[0].y;   // 猜的坐标整体挪过
      for (auto& q : gs) {
        Heap mine; for (size_t i = size_t(sure); i < q.b.pos.size(); i++) mine[{q.b.pos[i].x + dx, q.b.pos[i].y + dy}]++;
        for (auto& [at, n] : mine) { auto it = real.find(at); const int both = it == real.end() ? 0 : std::min(n, it->second); m.right += both; m.extra += n - both; }
        m.off += std::abs(q.b.n - (b.n - step)); m.lean += q.b.n - (b.n - step);
      }
      std::lock_guard<std::mutex> lock(mu); sum[k].right += m.right / MANY / all; sum[k].extra += m.extra / MANY / all; sum[k].off += m.off / MANY; sum[k].lean += m.lean / MANY; sum[k].sure += law.sure; sum[k].ms += ms; sum[k].n++;
    }
  });
  for (size_t k = 0; k < AT.size(); k++) if (auto& m = sum[k]; m.n) printf("拿走 %3d 张：看不见的牌，位置猜对 %3.0f%%，另外多猜了 %2.0f%%；总张数平均差 %.0f（偏 %+.0f）；断定规律 %3.0f%%；每次 %.0f ms\n", AT[k], 100 * m.right / m.n, 100 * m.extra / m.n, m.off / m.n, m.lean / m.n, 100.0 * m.sure / m.n, m.ms / m.n);
}

int main(int argc, char** argv) {
  std::string mode = argc > 1 ? argv[1] : "stats";
  if (const char* e = getenv("THREADS")) THREADS = atoi(e);
  if (const char* e = getenv("GUESSES")) GUESSES = atoi(e);
  if (const char* e = getenv("NT")) NT = atoi(e);
  if (const char* e = getenv("MILLIS")) MILLIS = atoi(e);
  if (const char* e = getenv("MOST")) MOST = atoi(e);
  if (const char* e = getenv("AGAIN")) AGAIN = atof(e);
  if (const char* e = getenv("SURE")) SURE = atof(e);
  if (const char* e = getenv("BRIM")) BRIM = atoi(e);
  if (const char* e = getenv("HARD")) HARD = atoi(e);
  if (const char* e = getenv("POOR")) POOR = atof(e);
  const char* file = getenv("NET") ? getenv("NET") : "net.bin"; auto net = std::make_unique<Net>();
  if (std::string(file) != "0") { if (!net->load(file)) return fprintf(stderr, "读不出网络权重 %s\n", file), 1; NET = net.get(); }
  if (const char* e = getenv("KNOW")) if (sscanf(e, "%d-%d", &KNOW0, &KNOW1) < 2) KNOW0 = 0, KNOW1 = atoi(e) ? 1 << 20 : 0;
  uint64_t seed0 = getenv("SEED") ? strtoull(getenv("SEED"), nullptr, 10) : 900000;
  Policy p = Policy::tuned();
  if (const char* e = getenv("WEIGHTS")) { std::string s = e; size_t at = 0; for (auto& x : p.w) { size_t k; x = std::stod(s.substr(at), &k); at += k + 1; } }

  if (mode == "stats") {
    auto Ls = levels(200, seed0); double n = 0, z = 0, open = 0, seen = 0, h = 0; int mn = 999, mx = 0;
    for (auto& L : Ls) {
      n += L.b.n; z += L.layers; mn = std::min(mn, L.b.n); mx = std::max(mx, L.b.n);
      std::vector<char> none(L.b.n, 0);
      for (int i = 0; i < L.b.n; i++) { open += L.b.blockers[i] == 0; seen += L.b.visible(i, none) >= SEEN; }
      h += *std::max_element(L.b.height.begin(), L.b.height.end());
    }
    printf("牌数 %.0f (%d~%d)  层数 %.1f  开局可点 %.1f  开局认得出 %.1f  最高的一摞 %.1f\n", n / 200, mn, mx, z / 200, open / 200, seen / 200, h / 200);
  } else if (mode == "base") {
    auto t0 = Clock::now(); auto Ls = levels(atoi(argv[2]), seed0); double tg = secs(t0); t0 = Clock::now();
    auto s = baseline(Ls, p, argc > 3 ? atoi(argv[3]) : 0, argc > 4 ? atoi(argv[4]) : 0, argc > 5 ? atoi(argv[5]) : 0); printf("快速策略：胜率 %.3f%%  平均差 %.2f 个道具  生成 %.1fs 对局 %.2fs\n", 100 * s.win, s.lack, tg, secs(t0));
  } else if (mode == "tune") {
    // 对角协方差的进化策略；目标是胜率加上一点进度
    double limit = atof(argv[2]); auto t0 = Clock::now(); Rng r(seed0);
    // 形状生成较慢，所以固定一批形状，每一代重新发牌
    auto pool = levels(1500, 5000000 + seed0); auto shapes = levels(500, 9000000); std::vector<Level> test;
    for (int k = 0; k < 20; k++) for (auto& L : shapes) { test.push_back(L); deal(test.back(), r); }
    auto obj = [](const Score& s) { return s.win + s.value; };
    Policy mean = p, sd; for (auto& x : sd.w) x = 1.0;
    const int L = 32, MU = 8; int gen = 0;
    auto gauss = [&] { double u = r.real() + 1e-12, v = r.real(); return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307 * v); };
    while (secs(t0) < limit) {
      std::vector<Level> batch = pool; for (auto& L : batch) deal(L, r);
      std::vector<std::pair<double, Policy>> pop;
      for (int k = 0; k < L; k++) { Policy q = mean; if (k) for (int d = 0; d < Policy::N; d++) q.w[d] += sd.w[d] * gauss(); pop.push_back({obj(baseline(batch, q, gen % 4 ? 2 : gen / 4 % 2, gen % 4 != 0)), q}); }
      std::sort(pop.begin(), pop.end(), [](auto& a, auto& b) { return a.first > b.first; });
      for (int d = 0; d < Policy::N; d++) {
        double m = 0, v = 0; for (int k = 0; k < MU; k++) m += pop[k].second.w[d] / MU;
        for (int k = 0; k < MU; k++) { double e = pop[k].second.w[d] - mean.w[d]; v += e * e / MU; }
        sd.w[d] = std::max(0.05, 0.8 * sd.w[d] + 0.2 * std::sqrt(v)); mean.w[d] = m;
      }
      gen++;
    }
    auto a = baseline(test, p, 2, 1), b = baseline(test, mean, 2, 1);
    printf("%d 代；测试集（移出2+洗牌1）：胜率 %.3f%% → %.3f%%，平均差 %.2f → %.2f 个道具\n", gen, 100 * a.win, 100 * b.win, a.lack, b.lack);
    for (int d = 0; d < Policy::N; d++) printf("%.3g%s", mean.w[d], d + 1 < Policy::N ? "," : "\n");
  } else if (mode == "guess") { accuracy(atoi(argv[2]), seed0, p);
  } else if (mode == "retry") {
    const int games = atoi(argv[2]), rollouts = atoi(argv[3]), most = atoi(argv[4]); auto Ls = levels(games, seed0); auto t0 = Clock::now();
    std::vector<int> done(size_t(games), 0); std::vector<double> met(size_t(most), 0); std::mutex mu;   // 第几次过的；每次开打时，平均已经见过几成的位置
    parallel(games, [&](int g) {
      Level L = Ls[size_t(g)]; std::vector<char> memo(size_t(L.b.n), 0); Rng r((seed0 + uint64_t(g)) * 131);
      for (int k = 0; k < most && !done[size_t(g)]; k++) {
        { std::lock_guard<std::mutex> lock(mu); met[size_t(k)] += double(std::count(memo.begin(), memo.end(), 1)) / L.b.n; }
        if (k) deal(L, r);
        if (!play(L, rollouts, {2, 1, 1}, (seed0 + uint64_t(g)) * 17 + uint64_t(k), 1 << 20, &memo).lack) done[size_t(g)] = k + 1;
      }
    });
    int left = games; for (int k = 1; k <= most && left; k++) {
      const int won = int(std::count(done.begin(), done.end(), k)); printf("第 %d 次：打了 %d 局（已见过 %.0f%% 的位置），过 %.1f%%；累计过 %.1f%%\n", k, left, 100 * met[size_t(k - 1)] / left, 100.0 * won / left, 100.0 * (games - left + won) / games); left -= won;
    }
    printf("每步 %d 次，移出 2 洗牌 1 撤回 1；用时 %.0fs\n", rollouts, secs(t0));
  } else if (mode == "open") {  // open 局数 推演次数 步数
    int games = atoi(argv[2]), n = atoi(argv[3]), stop = atoi(argv[4]); auto Ls = levels(games, seed0); std::vector<Game> out(games); auto t0 = Clock::now();
    parallel(games, [&](int g) { out[g] = play(Ls[g], n, {2, 1, 1}, seed0 + g, stop); });
    double m = 0, q = 0; for (auto& g : out) m += g.score / games; for (auto& g : out) q += (g.score - m) * (g.score - m);
    if (const char* f = getenv("OUT")) { FILE* fp = fopen(f, "w"); for (auto& g : out) fprintf(fp, "%.4f\n", g.score); fclose(fp); }
    double k = 0, z = 0; for (auto& g : out) k += g.looks, z += g.steps;
    printf("开局 %d 步、每步 %d 次：之后平均差 %.3f±%.3f 个道具  看一次点 %.2f 张  用时 %.0fs\n", stop, n, m, std::sqrt(q) / games, z / k, secs(t0));
  } else if (mode == "play") {
    int games = atoi(argv[2]), rollouts = atoi(argv[3]), mv = argc > 4 ? atoi(argv[4]) : 0, sh = argc > 5 ? atoi(argv[5]) : 0, un = argc > 6 ? atoi(argv[6]) : 0;
    auto Ls = levels(games, seed0); std::vector<Game> out(games); auto t0 = Clock::now();
    parallel(games, [&](int g) { out[g] = play(Ls[g], rollouts, {mv, sh, un}, seed0 + g); });
    int w = 0; double lack = 0, sq = 0, ms = 0, steps = 0, looks = 0; for (auto& g : out) { w += !g.lack; lack += g.lack; sq += g.lack * g.lack; ms += g.ms; steps += g.steps; looks += g.looks; }
    if (const char* f = getenv("OUT")) { FILE* fp = fopen(f, "w"); for (auto& g : out) fprintf(fp, "%d %d\n", g.lack, g.used); fclose(fp); }
    double used = 0; int won = 0; for (auto& g : out) if (!g.lack) won++, used += g.used;
    lack /= games; double se = std::sqrt(std::max(0.0, sq / games - lack * lack) / games);
    printf("推演 %d 次/步，移出 %d 洗牌 %d 撤回 %d：胜 %d/%d (%.1f%%)  平均差 %.2f±%.2f 个道具  看一次点 %.2f 张  每张 %.1f ms（单线程）  过了的局平均用掉 %.2f 个道具  总用时 %.0fs\n", rollouts, mv, sh, un, w, games, 100.0 * w / games, lack, se, steps / looks, ms / steps, used / std::max(1, won), secs(t0));
  }
}
