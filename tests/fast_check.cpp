// 独立的朴素建图作对照，也检查复用线程的同步与退出。可直接用 C++20 编译运行。
#include "core.hpp"
#include <cassert>
#include <cstdio>
#include <stdexcept>
using namespace sheep;

static bool crosses(const Pos& a, const Pos& b) {
  return a.z > b.z && std::abs(a.x - b.x) <= 7 && std::abs(a.y - b.y) <= 7;
}

static uint64_t pixels(const Pos& a, const Pos& b) {
  uint64_t out = 0;
  for (int j = 0; j < 64; j++) {
    const int x = b.x + j % 8, y = b.y + j / 8;
    if (x >= a.x && x < a.x + 8 && y >= a.y && y < a.y + 8) out |= 1ull << j;
  }
  return out;
}

static void geometry(Board& b, Rng& r) {
  b.build(); const int n = b.n;
  std::vector<std::vector<int>> below(n);
  std::vector<char> gone(n);
  for (char& g : gone) g = char(r.below(2));
  for (int j = 0; j < n; j++) {
    std::vector<int> over; uint64_t hidden = 0;
    for (int i = 0; i < n; i++) if (crosses(b.pos[i], b.pos[j])) {
      over.push_back(i);
      if (!gone[i]) hidden |= pixels(b.pos[i], b.pos[j]);
    }
    assert(std::equal(over.begin(), over.end(), b.above[j].begin(), b.above[j].end()));
    assert(b.visible(j, gone) == (64 - __builtin_popcountll(hidden)) / 64.);
    int direct = 0;
    for (int i : over) {
      if (std::any_of(over.begin(), over.end(), [&](int k) { return crosses(b.pos[i], b.pos[k]); })) continue;
      below[i].push_back(j);
      assert(direct < int(b.over[j].size()));
      auto& x = b.over[j][direct++];
      assert(x.id == i && x.mask == pixels(b.pos[i], b.pos[j]));
    }
    assert(b.blockers[j] == direct && int(b.over[j].size()) == direct);
  }
  for (int i = 0; i < n; i++) {
    auto& row = below[i];
    assert(std::equal(row.begin(), row.end(), b.under[i].begin(), b.under[i].end()));
    for (int k = 0; k < 4; k++) assert(b.four[i][k] == (k < int(row.size()) ? row[k] : n));
    int h = 1;
    for (int u : row) h = std::max(h, b.height[u] + 1);
    assert(b.height[i] == h);
  }
}

int main(int argc, char** argv) {
  Rng r{10817729}; Board b;
  const int games = argc > 1 ? std::atoi(argv[1]) : 200;
  for (int g = 0; g < games; g++) {
    b.pos.clear();
    const int n = g < 12 ? std::array<int,12>{0,1,31,32,63,64,65,127,128,129,639,640}[g] : r.below(360);
    for (int i = 0; i < n; i++) {
      const int x = g % 7 == 1 && i < 3 ? 1001 + i : g % 3 ? r.below(128) : r.below(18) * 4;
      b.pos.push_back({x - 58, r.below(95) - 40, r.below(15) - 7});
    }
    geometry(b, r);
  }
  // 让同层的重叠、边缘恰好相切，以及深塔都出现。
  b.pos.clear();
  for (int i = 0; i < MAXN; i++) b.pos.push_back({(i & 3) * 8, 0, i / 4});
  geometry(b, r);
  for (int k = 0; k < 160; k++) {
    int n = 1 + r.below(8); std::array<std::atomic<int>,8> hit{};
    team(n, [&](int id) { hit[id]++; });
    for (int i = 0; i < 8; i++) assert(hit[i] == (i < n));
    std::array<std::atomic<int>,257> flags{};
    share(n, 257, [&](int i) { flags[i]++; });
    for (auto& f : flags) assert(f == 1);
  }
  std::atomic<int> nested{0};
  team(3, [&](int i) { if (!i) share(3, 23, [&](int) { nested++; }); });
  assert(nested == 23);
  bool failed = false;
  try { team(4, [](int i) { if (i == 2) throw std::runtime_error("worker"); }); }
  catch (const std::runtime_error&) { failed = true; }
  assert(failed);
  team(4, [&](int) { nested++; });
  assert(nested == 27);
  printf("geometry=%d, synchronization=ok\n", games + 1);
}
