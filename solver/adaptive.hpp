// 从现在的截图出发，所有候选在同一批猜测上比较。只用于没有道具的大关。
#pragma once
#include "core.hpp"
#include "threat.hpp"
#define SHEEP_ADAPTIVE 3
namespace sheep {
enum { BELIEF = 1, RISK = 2, INFO = 4, ADAPT_ALL = BELIEF | RISK | INFO };

// 以本次画面的真实库存为准。在 think 临时把道具数量置零前判断。
// 开关可由离线验证程序逐个关闭。实际决策没有输入发牌方式或种子的接口。
template <class Frame>
inline void enableAdaptive(const Frame& v, int types, Budget& bud, Law& law, int mask = ADAPT_ALL) {
  const bool eligible = v.hidden < 0 && types >= 12 && !v.mixed && !v.moves && !v.shuffles && !v.undos &&
      std::none_of(v.out.begin(), v.out.end(), [](int n){ return n != 0; });
  bud.adapt = eligible ? (mask & ADAPT_ALL) : 0;
  if(eligible)law={};
  bud.blindMode=law.blindMode=eligible;
  law.flexible = bud.adapt & BELIEF;
  law.nominal = types;
}

struct Trial {
  std::array<float, 32> outcome{};
  int n = 0;
  double positive = 0, sum = 0, average = 0;
  // 给定一种揭牌结果，尝试利用它相对继续原路线的局部收益。
  void see(double edge) { positive += std::max(0., edge); sum += edge; }
  // 看完再决定，和看之前就必须决定用不用的差，作为下一次观察的价值。
  double information() const { return n ? (positive - std::max(0., sum)) / n : 0; }
  // 最差四分之一的平均。分位点刚好切到一个样本时，只取相应的权重。
  double tail() {
    if (!n) return 0;
    std::sort(outcome.begin(), outcome.begin() + n);
    double low = 0;
    for (int i = 0; 4*i < n; i++) low += std::min(4, n - 4*i) * outcome[size_t(i)];
    return low / n;
  }
};

// 第一步已走。仅把原来不知道、这次确实能认出的牌算作新消息。
// 可直接点的牌，看能否凭它破局。虽可辨认却还受压的牌，只影响后面的计划。
inline double reveal(const Sim::Data& before, const Sim& sim, int first) {
  const auto& d = sim.d;
  double best = -1;
  for (int t = 0; t < sim.kinds; t++) {
    const int shown = before.uns[t] - d.uns[t];
    if (shown <= 0) continue;
    const int ready = d.fr[t] - before.fr[t] + (first == t);
    const int near = d.cnt[t] + d.fr[t];
    const double edge = d.cnt[t] == 2 ? 1. : near >= 3 ? .63 : near >= 2 ? -.1 : -.65;
    best = std::max(best, ready ? edge : .35 * edge);
  }
  return best == -1 ? 0. : best;
}

inline float survive(Sim& sim, int horizon) {
  for (int step = 1; step < horizon; step++) {
    if (sim.done()) return sim.d.slot == 0 ? 1.f : 0.f;
    int k;
    if (!sim.best(k)) return .04f * float(step - 1) / float(horizon - 1);
    sim.dryStep(k);
  }
  if (sim.done()) return sim.d.slot == 0 ? 1.f : 0.f;
  return .04f + .96f * Threat::estimate(sim);
}

inline void probe(std::vector<Candidate>& c, const std::vector<Dealer>& table, const Policy& p, const Budget& bud) {
  if (c.size() < 2 || table.empty() || bud.rollouts < 8) return;
  std::stable_sort(c.begin(), c.end(), [](auto& x, auto& y) { return x.prior > y.prior; });
  const size_t k = std::min(c.size(), size_t(bud.width + 4));
  const int samples = std::clamp(bud.rollouts / 15, 8, 24);
  std::vector<Trial> stats(k);
  Rng rng(bud.seed + 901787);
  const int offset = rng.below(int(table.size()));
  for (int j = 0; j < samples; ++j) {
    const Dealer& d = table[(size_t(offset)+size_t(j)) % table.size()];
    Sim sim(d.g.b, p); d.deal(sim, rng);
    const auto start = sim.d;
    for (size_t i = 0; i < k; ++i) {
      const int action = c[i].tile;
      if (action < 0 || action >= d.g.b.n || start.where[action] < 0 || start.where[action] >= start.nopen) continue;
      sim.d = start;
      auto& stat = stats[i];
      sim.dryStep(action);
      if (bud.adapt & INFO) stat.see(reveal(start, sim, start.type[action]));
      if (bud.adapt & RISK) {
        float score=survive(sim,24);
        stat.average+=score;
        stat.outcome[size_t(stat.n)] = score;
      }
      ++stat.n;
    }
  }
  double total = 0, floor = 1.;
  std::vector<double> low(k);
  if (bud.adapt & RISK) for (size_t i = 0; i < k; ++i)
    if (stats[i].n >= samples / 2) {
      auto& s=stats[i];
      low[i]=.52*s.tail()+.48*s.average/s.n;
      floor=std::min(floor,low[i]);
    }
  for (size_t i = 0; i < c.size(); i++) {
    if (i < k && stats[i].n >= samples / 2) {
      auto& s = stats[i];
      double bias = 0;
      if (bud.adapt & RISK) bias += 3.8 * (low[i] - floor);
      if (bud.adapt & INFO) bias += 1.8 * s.information();
      c[i].prior *= float(std::exp(bias));
    }
    total += c[i].prior;
  }
  if (total > 0) for (auto& x : c) x.prior /= float(total);
}

}  // namespace sheep
