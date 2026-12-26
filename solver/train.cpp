// 训练网络（net.hpp）：train 秒数 输出文件 [起点文件]
//
// 两样一起学：
//   局面的高低：不搜索，每步直接选网络觉得最好的，飞快地打完一局又一局（每秒几千局），用真实的结局往回推（TD(λ)）；
//   走法的好坏：从这些对局里随机抽一些局面，用实战那种搜索想几百次，只学各种走法之间的差距。
// 对局用的牌位是随机生成的（levels.hpp），不用真实牌位，所以真实牌位可以拿来检验。
//
// 环境变量：THREADS=线程数；ASK=每局抽几个局面去搜索，0 = 只学第一样；SIMS=每次搜索推演多少次；LR=学习率；SEED=随机种子；
//   MAP=文件  只练这一种牌位（每行 x y z）。如果布局每天固定，知道布局以后可以专门练它
//   TRAIN_DAILY=1  用离线对局的布局分布练习，不读任何实机牌位
#include <cstdio>
#include <string>
#include "levels.hpp"
#include "tree.hpp"
using namespace sheep;
using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
static double env(const char* k, double d) { const char* v = getenv(k); return v ? atof(v) : d; }

constexpr int TYPES = 15;

static void init(Net& net, uint64_t seed) {
  Rng r(seed); auto gauss = [&](float s) { return s * float(std::sqrt(-2 * std::log(r.real() + 1e-12)) * std::cos(6.283185307 * r.real())); }; std::memset(static_cast<void*>(&net), 0, sizeof net);
  for (auto& row : net.emb) for (float& x : row) x = gauss(0.04f);
  for (float& x : net.b0) x = 0.2f;
  for (auto& row : net.w1) for (float& x : row) x = gauss(0.18f);
  for (auto& row : net.w2) for (float& x : row) x = gauss(0.25f);
  for (auto& row : net.w3) for (float& x : row) x = gauss(0.1f);
}

static void save(Net& net, const char* file) { FILE* f = fopen(file, "wb"); if (!f) { perror(file); exit(1); } fwrite(&Net::TAG, 4, 1, f); fwrite(net.raw(), 4, Net::SIZE, f); fclose(f); }

// 把输出的误差 dy 往回传，累加到梯度 g；da 是对“各行之和”的梯度，由调用者加到用到的各行上
static void back(const Net& net, const Net::Trace& t, const float* dy, Net& g, float* da) {
  float dk[Net::K] = {}, dh[Net::H] = {}; std::memset(da, 0, sizeof(float) * Net::D);
  for (int o = 0; o < Net::OUT; o++) if (dy[o] != 0) { g.b3[o] += dy[o]; for (int j = 0; j < Net::K; j++) { g.w3[o][j] += dy[o] * t.k[j]; dk[j] += dy[o] * net.w3[o][j]; } }
  for (int j = 0; j < Net::K; j++) { if (t.k[j] <= 0) dk[j] = 0; g.b2[j] += dk[j]; }
  for (int e = 0; e < Net::H; e++) { float s = 0; for (int j = 0; j < Net::K; j++) s += dk[j] * net.w2[e][j]; if (t.h[e] > 0) { dh[e] = s; for (int j = 0; j < Net::K; j++) g.w2[e][j] += dk[j] * t.h[e]; } }
  for (int j = 0; j < Net::H; j++) g.b1[j] += dh[j];
  for (int e = 0; e < Net::D; e++) if (t.a[e] > 0) { float s = 0; for (int j = 0; j < Net::H; j++) { s += dh[j] * net.w1[e][j]; g.w1[e][j] += dh[j] * t.a[e]; } da[e] = s; }
  for (int e = 0; e < Net::D; e++) g.b0[e] += da[e];
  da[Net::D - 1] += dy[3];
}

struct Adam {
  std::vector<float> m, v; uint64_t round = 0;
  Adam() : m(Net::SIZE, 0), v(Net::SIZE, 0) {}
  void step(Net& net, std::vector<std::unique_ptr<Net>>& grad, float lr) {
    round++; const float b1 = 0.9f, b2 = 0.999f, c1 = 1 - std::pow(b1, float(std::min<uint64_t>(round, 5000))), c2 = 1 - std::pow(b2, float(std::min<uint64_t>(round, 20000))); float* w = net.raw();
    for (size_t k = 0; k < Net::SIZE; k++) { float g = 0; for (auto& one : grad) g += one->raw()[k]; m[k] = b1 * m[k] + (1 - b1) * g; v[k] = b2 * v[k] + (1 - b2) * g * g; w[k] -= lr * (m[k] / c1) / (std::sqrt(v[k] / c2) + 1e-8f); }
  }
};

struct Step { Rows rows; int lack = 0; };                                  // 点完一张以后用到哪些行；到下一次选择之前又差了几个道具
struct Option { float q = 0, w = 0; int from = 0, minus = 0, plus = 0; };  // 搜索觉得这一步值多少、有多可信；比原局面少了、多了哪些行
struct Decision { std::vector<int16_t> id; int base = 0; std::vector<Option> opt; };

int main(int argc, char** argv) {
  if (argc < 3) return fprintf(stderr, "用法：train 秒数 输出文件 [起点文件]\n"), 2;
  const double limit = atof(argv[1]), lr0 = env("LR", 3e-4); const int T = int(env("THREADS", 8)), GAMES = 3, ASK = int(env("ASK", 3)), BATCH = 288, WARM = 20000; const size_t KEEP = 300000;
  const float lam = 0.9f, eps = 0.003f, soft = 0.3f, heat = 0.15f, keep = 0.999f;   // lam：往回推时看真实结局还是看网络自己的估计；eps、soft：偶尔走别的
  auto net = std::make_unique<Net>(); if (argc < 4) init(*net, uint64_t(env("SEED", 1))); else if (!net->load(argv[3])) return fprintf(stderr, "读不出 %s\n", argv[3]), 1;
  auto mean = std::make_unique<Net>(*net);   // 权重的滑动平均，比最后一刻的权重稳；搜索和存盘都用它
  // actor 在下面把所有图案均匀打乱。训练的搜索也必须按随机发牌推演，
  // 否则默认的 neat=1 会禁用传进来的平均网络，并错误地把同图案聚到相邻层。
  Budget bud; bud.neat = 0; bud.real = false;
  bud.rollouts = int(env("SIMS", 300)); const Policy pol = Policy::tuned();

  std::vector<Level> pool(4000);
  if (const char* only = getenv("MAP")) {
    FILE* f = fopen(only, "r"); if (!f) return perror(only), 1;
    pool.assign(1, Level{}); for (Pos q; fscanf(f, "%d %d %d", &q.x, &q.y, &q.z) == 3;) pool[0].b.pos.push_back(q);
    fclose(f); pool[0].b.build();
  } else {
    std::atomic<int> nx{0}; std::vector<std::thread> th;
    const bool typical = env("TRAIN_DAILY", 0) != 0;
    for (int t = 0; t < T; t++) th.emplace_back([&] { for (int k; (k = nx++) < int(pool.size());) {
      Rng r(0x5eed0000ull + uint64_t(k));
      pool[size_t(k)] = typical || k % 8 == 0 ? makeLevel(r) : k % 8 == 1 ? makeShape(r, TYPES, daily) : makeVaried(r);
    } });
    for (auto& t : th) t.join();
  }
  std::vector<std::vector<char>> open(pool.size());   // 开局认得出哪些牌
  for (size_t k = 0; k < pool.size(); k++) { std::vector<char> gone(size_t(pool[k].b.n), 0); for (int i = 0; i < pool[k].b.n; i++) open[k].push_back(pool[k].b.visible(i, gone) >= SEEN); }

  std::vector<std::unique_ptr<Net>> grad; for (int t = 0; t < T; t++) grad.push_back(std::make_unique<Net>());
  Adam adam; std::vector<Decision> buf; size_t at = 0; uint64_t round = uint64_t(env("SEED", 1)) << 24; const auto t0 = Clock::now(); double nextLog = 0; long games = 0, asked = 0;
  struct Tally { double lack = 0, won = 0, n = 0, gap = 0, w = 0, same = 0, seen = 0, off = 0; } sum;
  while (secs(t0) < limit) {
    const double frac = secs(t0) / limit, lr = lr0 * (frac < 0.5 ? 1.0 : std::pow(0.04, frac * 2 - 1));   // 后一半时间学习率慢慢降到 4%
    for (auto& g : grad) std::memset(static_cast<void*>(g.get()), 0, sizeof(Net));
    std::vector<Tally> tally(static_cast<size_t>(T)); std::vector<std::vector<Decision>> fresh(static_cast<size_t>(T)); std::vector<std::thread> th;

    // 快速打几局，学局面的高低；顺便抽几个局面去搜索
    auto actor = [&](int id) {
      Net& g = *grad[size_t(id)]; Tally& mine = tally[size_t(id)]; std::vector<Step> path;
      for (int k = 0; k < GAMES; k++) {
        Rng r(round * 1000003ull + uint64_t(id * GAMES + k) + 77); const size_t which = size_t(r.below(int(pool.size()))); const Board& b = pool[which].b; const size_t n = size_t(b.n);
        std::vector<int8_t> ty(n); { const int g0 = r.below(TYPES); for (int j = 0; j < b.n; j++) ty[size_t(j)] = int8_t((j / 3 + g0) % TYPES); for (int j = 0; j < b.n; j++) std::swap(ty[size_t(j)], ty[size_t(j + r.below(b.n - j))]); }
        State s; s.gone.assign(n, 0); s.type.assign(n, UNKNOWN); s.moves = 2; s.shuffles = 1; s.undos = 1; const bool standard = r.below(4) != 0; if (!standard) s.moves = r.below(4), s.shuffles = r.below(2), s.undos = r.below(2);
        for (size_t i = 0; i < n; i++) if (open[which][i]) s.type[i] = ty[i];
        Sim sim(b, pol); sim.salt = r.next(); sim.load(s, ty); Eye eye(net.get(), b, TYPES); path.clear(); int lack = 0, since = 0; const bool noisy = r.below(2) == 0;
        std::vector<int> when; for (int q = 0; q < ASK; q++) when.push_back(r.below(b.n));
        std::vector<Sim::Data> snap;
        while (!sim.done()) {
          int cand[96], m = 0; Eye::legal(sim, TYPES, [&](int i) { if (m < 96) cand[m++] = i; });
          if (!m) { const int was = lack; sim.rescue(lack); since += lack - was; if (lack > 30) break; continue; }
          int pick = cand[0]; eye.look(sim);
          if (m > 1) {
            for (int w : when) if (w == int(path.size())) { snap.push_back(sim.d); break; }
            float y[Net::OUT], key[96], top = -1e30f; for (int j = 0; j < m; j++) { eye.value(sim, cand[j], y); key[j] = y[0] / heat; if (key[j] > top) top = key[j], pick = cand[j]; }
            if (r.real() < eps) pick = cand[r.below(m)];
            else if (noisy) { float all = 0; for (int j = 0; j < m; j++) all += key[j] = std::exp((key[j] - top) / soft); float z = float(r.real()) * all; int j = 0; while (j < m - 1 && (z -= key[j]) > 0) j++; pick = cand[j]; }
          }
          if (!path.empty()) path.back().lack = since;
          since = 0; path.emplace_back(); eye.after(sim, pick, path.back().rows); sim.step(pick);
        }
        if (!path.empty()) path.back().lack = since;
        if (standard && !noisy) mine.lack += lack, mine.won += lack == 0, mine.n++;
        // 从结局往回推。三个目标：-(还差几个道具)、0.5^差几个、一个都不差的概率
        float next[3] = {0, 1, 1}, guess[3] = {0, 1, 1}; if (!sim.done()) next[1] = next[2] = guess[1] = guess[2] = 0;
        for (size_t q = path.size(); q-- > 0;) {
          const Step& p = path[q]; float acc[Net::D] = {}, da[Net::D], dy[Net::OUT] = {}; Net::Trace tr; for (int e = 0; e < p.rows.n; e++) Eye::add(acc, net->emb[p.rows.id[e]]);
          net->run(acc, tr); const float y[3] = {tr.y[0], float(sigmoid(tr.y[1])), float(sigmoid(tr.y[2]))}, cost[3] = {1.f, std::pow(0.5f, float(p.lack)), p.lack ? 0.f : 1.f};
          for (int o = 0; o < 3; o++) { const float target = cost[o] * ((1 - lam) * guess[o] + lam * next[o]) - (o ? 0.f : float(p.lack)); next[o] = target; guess[o] = y[o]; dy[o] = y[o] - target; }
          dy[0] = 0.1f * std::clamp(dy[0], -3.f, 3.f); dy[1] *= 2; for (float& x : dy) x /= float(T * GAMES * 60);
          back(*net, tr, dy, g, da); for (int e = 0; e < p.rows.n; e++) Eye::add(g.emb[p.rows.id[e]], da);
        }
        for (auto& d : snap) {
          Guess one{b, {}, {}, {}}; State& z = one.s; z.gone.assign(n, 0); z.type.assign(n, UNKNOWN); for (int i = 0; i < b.n; i++) { const bool on = d.blk[i] || d.where[i] >= 0; z.gone[size_t(i)] = !on; if (!on || !d.blk[i] || d.vis[i]) z.type[size_t(i)] = d.type[i]; }
          z.moves = d.moves; z.shuffles = d.shuffles; z.undos = d.undos; z.last = d.last; z.held = d.held; z.bar.assign(d.bar, d.bar + d.slot); for (int t = 0; t < MAXT; t++) z.out[size_t(t)] = d.out[t];
          Budget mind = bud; mind.seed = r.next() >> 20; const auto c = search({one}, TYPES, pol, mean.get(), mind); if (c.size() < 2) continue;
          Sim view(b, pol); view.d = d; std::memcpy(view.tot, sim.tot, sizeof view.tot); view.kinds = sim.kinds; eye.look(view); Decision x; x.id.assign(eye.base.id, eye.base.id + eye.base.n); x.base = eye.base.n;
          for (auto& q : c) if (q.runs >= 6) {
            Rows minus, plus; eye.change(view, q.tile, minus, plus); x.opt.push_back({float(q.value), std::min(1.f, float(q.runs) / 30), int(x.id.size()), minus.n, plus.n});
            x.id.insert(x.id.end(), minus.id, minus.id + minus.n); x.id.insert(x.id.end(), plus.id, plus.id + plus.n);
          }
          if (x.opt.size() > 1) fresh[size_t(id)].push_back(std::move(x));
        }
      }
    };
    for (int t = 1; t < T; t++) th.emplace_back(actor, t);
    actor(0); for (auto& t : th) t.join();
    th.clear(); round++; games += T * GAMES;
    for (auto& f : fresh) for (auto& d : f) { asked++; if (buf.size() < KEEP) buf.push_back(std::move(d)); else buf[at] = std::move(d); at = (at + 1) % KEEP; }

    // 从搜索过的局面里抽一批，学各种走法之间的差距：平均高低不管，只看谁比谁好多少
    auto ranker = [&](int id) {
      Net& g = *grad[size_t(id)]; Tally& mine = tally[size_t(id)]; Rng r(round * 977 + uint64_t(id)); std::vector<Net::Trace> tr(96); const float scale = 1.f / float(BATCH);
      for (int k = 0; k < BATCH / T; k++) {
        const Decision& x = buf[size_t(r.next() % buf.size())]; const size_t m = x.opt.size(); float acc[Net::D] = {}, all[Net::D] = {}, w = 0, a0 = 0, a1 = 0, b0 = 0, b1 = 0, t0[96], t1[96]; size_t best = 0, truth = 0;
        for (int e = 0; e < x.base; e++) Eye::add(acc, net->emb[x.id[size_t(e)]]);
        for (size_t j = 0; j < m; j++) {
          const Option& o = x.opt[j]; float a[Net::D]; std::memcpy(a, acc, sizeof a); const int16_t* ids = &x.id[size_t(o.from)]; for (int e = 0; e < o.minus; e++) Eye::sub(a, net->emb[ids[e]]); for (int e = 0; e < o.plus; e++) Eye::add(a, net->emb[ids[o.minus + e]]);
          net->run(a, tr[j]); const float q = std::clamp(o.q, 1e-3f, 0.999f); t0[j] = std::log2(q); t1[j] = std::log(q / (1 - q)); w += o.w; a0 += o.w * tr[j].y[0]; a1 += o.w * tr[j].y[1]; b0 += o.w * t0[j]; b1 += o.w * t1[j];
          if (tr[j].y[1] > tr[best].y[1]) best = j;
          if (o.q > x.opt[truth].q) truth = j;
        }
        for (size_t j = 0; j < m; j++) {
          const Option& o = x.opt[j]; float dy[Net::OUT] = {}, da[Net::D]; const float d0 = (tr[j].y[0] - a0 / w) - (t0[j] - b0 / w), d1 = (tr[j].y[1] - t1[j]) - (a1 - b1) / w; dy[0] = scale * 0.3f * o.w * std::clamp(d0, -1.f, 1.f); dy[1] = scale * o.w * std::clamp(d1, -1.f, 1.f); mine.gap += o.w * d1 * d1; mine.w += o.w;
          back(*net, tr[j], dy, g, da); const int16_t* ids = &x.id[size_t(o.from)]; for (int e = 0; e < o.minus; e++) Eye::sub(g.emb[ids[e]], da); for (int e = 0; e < o.plus; e++) Eye::add(g.emb[ids[o.minus + e]], da);
          Eye::add(all, da);
        }
        for (int e = 0; e < x.base; e++) Eye::add(g.emb[x.id[size_t(e)]], all);
        mine.seen++; mine.same += best == truth; mine.off += (a1 - b1) / w;
      }
    };
    if (int(buf.size()) > WARM) { for (int t = 1; t < T; t++) th.emplace_back(ranker, t); ranker(0); for (auto& t : th) t.join(); }
    adam.step(*net, grad, float(lr)); { const float* w = net->raw(); float* e = mean->raw(); for (size_t k = 0; k < Net::SIZE; k++) e[k] = keep * e[k] + (1 - keep) * w[k]; }

    for (auto& t : tally) sum.lack += t.lack, sum.won += t.won, sum.n += t.n, sum.gap += t.gap, sum.w += t.w, sum.same += t.same, sum.seen += t.seen, sum.off += t.off;
    if (secs(t0) > nextLog && sum.n) {
      printf("%5.0f 秒 %8ld 局 %7ld 次搜索  不搜索时：过关 %.2f%%  平均差 %.3f 个道具", secs(t0), games, asked, 100 * sum.won / sum.n, sum.lack / sum.n); if (sum.seen) printf("  和搜索的差距 %.3f  最好的一步相同 %.0f%%", std::sqrt(sum.gap / sum.w), 100 * sum.same / sum.seen), printf("  整体偏 %+.3f", sum.off / sum.seen);
      printf("\n"); fflush(stdout); sum = {}; nextLog += limit / 40;
    }
  }
  save(*mean, argv[2]);
}
