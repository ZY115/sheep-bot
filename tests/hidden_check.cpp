// 独立验算暗牌残局。把所有可能的完整牌面列出来，只用各列顶牌来划分玩家能分辨的情况。
// 求解器按未分配的图案数量搜索。这里没有使用它的状态转移、遮挡图、缺牌计算或缓存。
#include "tree.hpp"
#include <cassert>
#include <cstdio>
#include <map>
#include <random>
#include <unordered_map>
#include <vector>
using namespace sheep;

struct Reference {
  using Deck = std::vector<int>;
  int width = 3, held = -1, size = 0, out = -1;
  std::vector<int> bar;
  std::vector<Deck> worlds;
  std::unordered_map<uint64_t, bool> memory;
  using Depth = std::array<int, 3>;
  bool can(unsigned subset, Depth depth, bool free, unsigned* best = nullptr) {
    const uint64_t key = ((uint64_t(subset) << 1 | free) << 12) |
      unsigned(depth[0] * 256 + depth[1] * 16 + depth[2]);
    if (!best) if (auto hit = memory.find(key); hit != memory.end()) return hit->second;
    std::map<Depth, unsigned> split;
    for (unsigned left = subset; left; left &= left-1) {
      const int j = __builtin_ctz(left);
      Depth top{-1,-1,-1};
      for (int i=0; i<width; i++) {
        const int ix = i + width*depth[i];
        if (ix < size) top[i] = worlds[j][ix];
      }
      split[top] |= 1u << j;
    }
    if (split.size()>1) {
      assert(!best);
      for (auto& [view, s] : split) if (!can(s, depth, free)) return memory[key] = false;
      return memory[key] = true;
    }
    const auto& top=split.begin()->first;
    const auto& deck = worlds[__builtin_ctz(subset)];
    std::array<int, 8> count{};
    for (int t:bar) count[t]++;
    for (int i=0;i<width;i++) for (int k=0;k<depth[i];k++) count[deck[i+width*k]]++;
    if (out >= 0 && !free) count[out]++;
    int slot = 0;
    for (int& c:count) { c %= 3; slot += c; }
    if (depth[0] + depth[1] + depth[2] == size && !free) return memory[key] = slot == 0;
    bool ok=false;
    for (int i=0;i<=width;i++) {
      if (best && held == i) continue;
      const int t = i == width ? (free ? out : -1) : top[i];
      if (t<0 || (slot==6 && count[t]!=2)) continue;
      Depth next=depth;
      if (i < width) next[i]++;
      if (!can(subset,next,free && i != width)) continue;
      ok=true;
      if (best) *best |= 1u << i;
      else break;
    }
    memory[key]=ok;
    return ok;
  }
};

int main(int argc, char** argv) {
  const int trials = argc > 1 ? std::atoi(argv[1]) : 500;
  std::mt19937 rng(831401);
  int tested=0, solvable=0, wouldCheat=0, capped=0;
  while (tested<trials) {
    Reference r;
    const int t=4+int(rng()%3), start=int(rng()%5)+2, dark=2+int(rng()%3);
    Reference::Deck deck;
    for (int i=0;i<t*3;i++) deck.push_back(i%t);
    std::shuffle(deck.begin(),deck.end(),rng);
    int taken=0;
    for (;taken<start;taken++) {
      int k=deck.back(); deck.pop_back();
      auto it=std::find(r.bar.begin(),r.bar.end(),k);
      if (std::count(r.bar.begin(),r.bar.end(),k)==2) break;
      if (it!=r.bar.end()) ++it;
      r.bar.insert(it,k);
    }
    if (taken<start) continue;
    if (rng()%3==0) {r.out=deck.back();deck.pop_back();}
    r.size=int(deck.size());
    if (r.size < r.width+dark) continue;
    if (rng()%6==0) r.held=int(rng()%r.width);
    std::vector<int> unknown, vals;
    for (int i=r.width;i<r.size;i++) unknown.push_back(i);
    std::shuffle(unknown.begin(),unknown.end(),rng); unknown.resize(dark);
    for (int i:unknown) vals.push_back(deck[i]);
    std::sort(vals.begin(),vals.end());
    bool full=false;
    for (int k:vals) full |= std::count(vals.begin(),vals.end(),k)==3;
    if (full || vals[0]==vals.back()) continue;
    do {
      for (int j=0;j<dark;j++) deck[unknown[j]]=vals[j];
      r.worlds.push_back(deck);
    } while (std::next_permutation(vals.begin(),vals.end()));
    for (int j:unknown) deck[j]=UNKNOWN;
    unsigned best=0, all=(1u << r.worlds.size())-1;
    const bool can=r.can(all,{},r.out>=0,&best);
    if (!can) {
      bool easy=true;
      for (unsigned left=all; left && easy; left &= left-1) {
        unsigned mask=0;
        easy=r.can(left & -left,{},r.out>=0,&mask);
      }
      wouldCheat+=easy;
    }
    ++tested;
    solvable+=can;
    Guess g; g.s.bar=r.bar; g.s.type=deck; g.s.held=r.held; g.s.gone.assign(deck.size(),0);
    if (r.out>=0) g.s.out[r.out]=1;
    for (int i=0;i<r.size;i++) {
      g.b.pos.push_back({12*(i%r.width), 4*(i/r.width), 10-i/r.width});
      g.lit.push_back(i<r.width);
    }
    g.b.build();
    HiddenEnding e; const bool proof=e.solve(g,50000,true);
    if (e.exhausted) { ++capped; assert(!proof); continue; }
    assert(proof==can);
    if (proof) {
      const int move=e.first>=0?e.first:r.width;
      assert((e.first>=0 || e.first==-1-r.out) && move<=r.width && (best & (1u << move)));
      Budget b; b.rollouts=1;
      const auto options=search({g},t,Policy::sorted(),nullptr,b);
      assert(!options.empty() && options[0].tile==e.first && options[0].routeMoves==0);
    }
    HiddenEnding stopped;
    assert(!stopped.solve(g,0,true));
    g.uncertain=true; HiddenEnding guessed;
    assert(!guessed.solve(g,50000,true));
  }
  printf("hidden_2_to_4 tested=%d solvable=%d clairvoyant_only=%d budget=%d mismatches=0\n",tested,solvable,wouldCheat,capped);
}
