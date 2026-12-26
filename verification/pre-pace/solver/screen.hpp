// 把模拟的牌局变成“只看屏幕”能知道的信息，给离线评测（bench）和自查（check）用
#pragma once
#include "guess.hpp"
#include "levels.hpp"
namespace sheep {

inline State fresh(const Level& L) { State s; s.gone.assign(L.b.n, 0); s.type.assign(L.b.n, UNKNOWN); return s; }

inline void look(const Level& L, State& s) {  // 把露出足够面积的牌翻译成已知图案
  for (int i = 0; i < L.b.n; i++) if (s.type[i] == UNKNOWN && !s.gone[i] && L.b.visible(i, s.gone) >= SEEN) s.type[i] = L.type[i];
}

// 模拟“只看屏幕”：把真实局面里露出来的部分整理成 View。id[i] 是第 i 张牌的真实编号
// memo：以前打同一个布局时，哪些牌的位置见过
inline View screen(const Level& L, const State& s, std::vector<int>& id, const std::vector<char>* memo = nullptr) {
  View v; v.mixed = s.mixed; v.bar = s.bar; v.out = s.out; v.moves = s.moves; v.shuffles = s.shuffles; v.undos = s.undos; id.clear(); const Board& b = L.b;
  for (int i = 0; i < b.n; i++) if (s.gone[i]) v.cleared[L.type[i]]++;
  for (int t : s.bar) v.cleared[t]--;
  for (int t = 0; t < MAXT; t++) v.cleared[t] -= s.out[t];
  // 层数只能由见过的牌推出来，不能直接给真实的 z
  auto met = [&](int i) { return s.gone[i] || s.type[i] != UNKNOWN || (memo && (*memo)[size_t(i)]); };
  std::vector<int> lev(b.n, 0), order(b.n); for (int i = 0; i < b.n; i++) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return b.pos[x].z > b.pos[y].z; });
  for (int j : order) if (met(j)) { lev[j] = 1; for (int i : b.above[j]) if (met(i)) lev[j] = std::max(lev[j], lev[i] + 1); }
  for (int i = 0; i < b.n; i++) {
    const Pos q = b.pos[i];
    if (s.gone[i]) { if (i == s.last) v.last = int(v.past.size()), v.lastType = L.type[i]; v.past.push_back({q.x, q.y, -lev[i]}); v.pastType.push_back(L.type[i]); continue; }
    if (met(i)) {
      int pile = 0;  // 盲堆：正下方是一串各错开 1 个单位的牌，边缘看得见，数得出来。撤回以后可能已经认得其中一张，再往下的归它数
      for (int j = i; j >= 0;) { int nx = -1; for (int u : b.under[j]) if (std::abs(b.pos[u].x - b.pos[j].x) + std::abs(b.pos[u].y - b.pos[j].y) == 1) nx = u; if (nx >= 0 && met(nx)) break; pile += nx >= 0; j = nx; }
      bool up = false; for (int j : b.above[i]) up |= !s.gone[j];
      v.pos.push_back({q.x, q.y, -lev[i]}); v.type.push_back(s.type[i]); v.pile.push_back(pile); v.lit.push_back(!up); id.push_back(i);
      if (i == s.held) v.held = int(v.pos.size()) - 1;
    } else for (int dy : {0, 4}) for (int dx : {0, 4}) {  // 露得太少、认不出的牌：只知道那里有牌
      Pos c{q.x + dx, q.y + dy, 0}; bool hid = false;
      for (int j : b.above[i]) if (!s.gone[j]) { auto& a = b.pos[j]; hid |= a.x < c.x + 4 && c.x < a.x + TILE && a.y < c.y + 4 && c.y < a.y + TILE; }
      if (!hid) v.fog.push_back({c.x, c.y});
    }
  }
  return v;
}

}  // namespace sheep
