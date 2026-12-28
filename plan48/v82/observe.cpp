// 命令行接口：decide 网络权重文件。从标准输入读一个局面，输出候选步骤，最好的在第一行。
//
// 输入：types moves shuffles undos hidden rollouts millis threads seed guesses most mixed
//       bar n t...            槽里的图案，从左到右
//       cleared c0 c1 ...     已消除的张数，共 types 个
//       out c0 c1 ...         已移出、可随时点回来的张数，共 types 个
//       tiles n               后面 n 行：x y z type pile lit（type=-1 认不出；pile=-1 确定下面没有别的牌；lit=0 暗的，现在不能点）
//       past n                后面 n 行：x y z type，已经拿走的牌原来的位置和图案（type=-1 不记得）
//       last i t held         past 里第 i 张是刚拿走、还在槽里的，图案是 t，撤回就是把它放回去；-1 -1 = 没有
//                             tiles 里第 held 张是刚撤回的，下一步先不选它；-1 = 没有
//       fog n                 后面 n 行：x y，看得出有暗牌、但认不出是哪张的地方（四分之一张牌的左上角）
//       mind n                后面 n 行：上一步输出的那些 mind，去掉开头的 mind 原样带回来；新的一局 n = 0
//       hidden = 看不见的牌还有几张，-1 = 不知道，按关卡的套路推算；guesses = 编几种可能的牌位一起考虑；most = 一次最多给出几步；
//       mixed = 1：这一局洗过牌
// 输出：第一行 "left n"，估计牌堆里还有几张。然后每行 "编号 胜率 价值 推演次数 完整路线移出次数"；编号 -1-t 表示点回一张已移出的 t。
//       再一行 "line 编号..."：从最好的一步开始，可以连着点的几张，中间不用再看画面。
//       普通模式按道具缺口打分。盲打模式的价值综合存活进度和无道具通关估计，不能直接当实测通关率。
//       不用道具就走不下去时，改为输出一行 "stuck 移出的价值 洗牌的价值 撤回的价值 编号"（-1 = 没有这个道具）；编号是复活前点满槽的那张，99999 = 没有。
//       最后若干行 "mind 内容"，记着推断出了什么，下一步从这里接着想会更准：tower 份数 十二个数 = 塔可能在哪；law 是不是 几组 差几组 = 断定了是照真机的规律发的牌，由此反推一共有几组牌。
#include <cstdio>
#include <iostream>
#include <string>
#include <sstream>
#include "guess.hpp"
#include "tree.hpp"
#include "networks.hpp"
#include "known.hpp"
#include "gpu/observed.hpp"
using namespace sheep;
namespace {
std::unique_ptr<lane::PolicyInput> observed;
lane::Trail publicTrail;
}

constexpr int HARD = 10;  // 看着不太稳的时候，最多多想这么多倍

static int answer(std::istream& input, const Networks* networks) {
  View v; Budget bud; int types, guesses; std::string word; int n;
  auto bad = [](const char* m) { std::cerr << "输入错误：" << m << "\n"; return 2; };
  if (!(input >> types >> v.moves >> v.shuffles >> v.undos >> v.hidden >> bud.rollouts >> bud.millis >> bud.threads >> bud.seed >> guesses >> bud.most >> v.mixed)) return bad("参数");
  if (types < 1 || types > MAXT) return bad("图案种类数");
  if (bud.threads > 128 || guesses > 1024 || bud.rollouts < 0 || bud.millis < 0) return bad("推演参数");
  if (!(input >> word >> n) || word != "bar" || n < 0 || n >= CAP) return bad("槽");
  v.bar.resize(n); for (int& t : v.bar) if (!(input >> t) || t < 0 || t >= types) return bad("槽内图案");
  if (!(input >> word) || word != "cleared") return bad("cleared");
  for (int t = 0; t < types; t++) if (!(input >> v.cleared[t]) || v.cleared[t] < 0 || v.cleared[t] > 2 * MAXN) return bad("cleared 数量");
  if (!(input >> word) || word != "out") return bad("out");
  for (int t = 0; t < types; t++) if (!(input >> v.out[t]) || v.out[t] < 0 || v.out[t] > 100) return bad("out 数量");
  if (!(input >> word >> n) || word != "tiles" || n < 0) return bad("tiles");
  if (n > MAXN) return bad("牌太多");
  const int tiles = n; int piles = 0;
  for (int i = 0; i < n; i++) {
    Pos q; int t, k, lit;
    if (!(input >> q.x >> q.y >> q.z >> t >> k >> lit) || t >= types) return bad("牌");
    if (k > MAXN) return bad("牌太多");
    v.pos.push_back(q); v.type.push_back(t < 0 ? UNKNOWN : t); v.pile.push_back(std::max(-1, k)); v.lit.push_back(lit != 0); piles += std::max(0, k);
  }
  if (n + piles + 8 > MAXN) return bad("牌太多");
  if (v.hidden >= 0) v.hidden = std::min(v.hidden, MAXN - 8 - n - piles);
  if (!(input >> word >> n) || word != "past" || n < 0 || n > 2 * MAXN) return bad("past");
  v.past.resize(n); v.pastType.resize(n); for (int i = 0; i < n; i++) if (!(input >> v.past[i].x >> v.past[i].y >> v.past[i].z >> v.pastType[i]) || v.pastType[i] >= types) return bad("past");
  if (!(input >> word >> v.last >> v.lastType >> v.held) || word != "last" || v.last < -1 || v.last >= n || v.lastType >= types || (v.last >= 0 && v.lastType < 0) || v.held < -1 || v.held >= tiles) return bad("last");
  if (v.last >= 0 && std::find(v.bar.begin(), v.bar.end(), v.lastType) == v.bar.end()) v.last = -1, v.lastType = UNKNOWN;
  {   // 槽里认错了一张也不能乱套：一样的挨着放；多出来的（三张一样却没消掉，说明其实不是一种）当成另外的图案，占着格子
    std::vector<int> tidy; for (size_t i = 0; i < v.bar.size(); i++) if (const int t = v.bar[i]; std::find(v.bar.begin(), v.bar.begin() + long(i), t) == v.bar.begin() + long(i))
      for (int k = int(std::count(v.bar.begin(), v.bar.end(), t)); k > 0; k--) tidy.push_back(k > 2 && types < MAXT ? types++ : t);
    v.bar = tidy;
  }
  if (!(input >> word >> n) || word != "fog" || n < 0 || n > 4 * MAXN) return bad("fog");
  v.fog.resize(n); for (auto& f : v.fog) if (!(input >> f[0] >> f[1])) return bad("fog 位置");

  std::vector<Tower> mind; Law law;
  // 只拿以前点过或亮着的牌核对上一帧。层号会随着识别改变，不能拿来认同一局。
  // 撤回可能少一张，少量漏识也允许。旧格式没有 anchor，仍逐座检查塔。
  bool stale = false, anchored = false;
  Progress progress;
  auto matches = [&](int x, int y, int t) {
    auto match = [&](const Pos& p, int k) { return p.x == x && p.y == y && (k < 0 || t < 0 || k == t); };
    for (size_t i = 0; i < v.past.size(); i++) if (match(v.past[i], v.pastType[i])) return true;
    for (size_t i = 0; i < v.pos.size(); i++) if (match(v.pos[i], v.type[i])) return true;
    return false;
  };
  if (!(input >> word >> n) || word != "mind" || n < 0 || n > 1000) return bad("mind");
  for (int i = 0; i < n; i++) {
    if (!(input >> word)) return bad("mind 种类");
    if (word == "progress") {
      if (!(input >> progress.used >> progress.total) || progress.used < 0 || progress.used > MAXN ||
          progress.total < progress.used || progress.total > MAXN) return bad("mind 进度");
      continue;
    }
    if (word == "anchor") {
      anchored = true;
      int taken, size, hits = 0;
      if (!(input >> taken >> size) || taken < 0 || taken > 2 * MAXN || size < 0 || size > 24) return bad("mind 牌面");
      for (int i = 0; i < size; i++) {
        int x, y, t;
        if (!(input >> x >> y >> t) || t < UNKNOWN || t >= MAXT) return bad("mind 牌面");
        hits += matches(x, y, t);
      }
      stale |= taken > int(v.past.size()) + 1 || (size >= 4 && hits * 3 < size * 2);
      continue;
    }
    if (word != "law" && word != "tower") return bad("mind 种类");
    if (word == "law") { if (!(input >> law.sure >> law.groups >> law.slack) || law.groups < 0 || law.groups > MAXN || law.slack < 0 || law.slack > MAXN) return bad("mind 规律"); continue; }
    Tower t; int copies; if (!(input >> copies) || copies < 1 || copies > 1000) return bad("mind 份数");
    for (int* d : t.dials()) if (!(input >> *d) || *d < -100000 || *d > 100000) return bad("mind 内容");
    if (mind.size() + size_t(copies) > 1024) return bad("mind 份数过多");
    mind.insert(mind.end(), size_t(copies), t);
  }

  if (stale) mind.clear(), law = {};
  if (stale || !anchored) progress = {};
  enableAdaptive(v, types, bud, law);
  // 暂存牌与洗牌后的局面仍然按实际的零库存打。不能退回按“再多给几次移出”来评分。
  if (v.hidden<0 && types>=12 && !v.moves && !v.undos && !v.shuffles &&
      (v.mixed || std::any_of(v.out.begin(), v.out.end(), [](int n){return n>0;}))){
    law={};law.nominal=types;
    bud.afterItem=bud.blindMode=law.blindMode=true;
  }
  const Net* net = networks->pick(bud);
  bud.hard = HARD;
  Plan a;
  if(observed && observed->flow.choose(v,types,bud,a,*observed,&publicTrail)){
    mind.clear();
  }else{
    Muse muse(v, bud.seed, bud.threads, &mind, law);
    a = think([&](const Law& now) { return muse(std::max(1, guesses), now); }, types, net, bud, law);
    if(bud.blindMode && !bud.afterItem)protectKnown(v,a);
  }
  printf("left %.0f\n", progress.update(v, a.left)); for (auto& x : a.c) printf("%d %.5f %.5f %d %d\n", x.tile, x.win, x.value, x.runs, x.routeMoves);
  if (a.c.empty()) printf("stuck %.5f %.5f %.5f %d\n", a.item[MOVE], a.item[SHUFFLE], a.item[UNDO], a.next); else { printf("line"); for (int i : a.line) printf(" %d", i); printf("\n"); }
  std::map<std::array<int, 12>, int> same; for (auto& t : mind) { std::array<int, 12> k; const auto d = t.dials(); for (size_t i = 0; i < k.size(); i++) k[i] = *d[i]; same[k]++; }
  for (auto& [k, copies] : same) { printf("mind tower %d", copies); for (int d : k) printf(" %d", d); printf("\n"); }
  if (law.sure || law.groups > 0) printf("mind law %d %.3f %.3f\n", int(law.sure), law.groups, law.slack);
  if (progress.total > 0) printf("mind progress %d %.4f\n", progress.used, progress.total);
  if (!mind.empty() || law.sure || law.groups > 0 || progress.total > 0) {
    std::vector<std::array<int, 3>> seen;
    for (size_t i = 0; i < v.past.size() && seen.size() < 24; i++)
      if (v.past[i].x < FAR) seen.push_back({v.past[i].x, v.past[i].y, v.pastType[i]});
    for (size_t i = 0; i < v.pos.size() && seen.size() < 24; i++)
      if (v.lit[i] && v.pos[i].x < FAR) seen.push_back({v.pos[i].x, v.pos[i].y, v.type[i]});
    printf("mind anchor %zu %zu", v.past.size(), seen.size());
    for (auto& a : seen) printf(" %d %d %d", a[0], a[1], a[2]);
    printf("\n");
  }
  return 0;
}

// 缺省仍接受原来的一次性输入。--session 使用本机父进程传进来的标准输入输出，
// 每次先读字节长度，再在独立的流里解析一份完整局面。只复用网络和工作线程。
int main(int argc, char** argv) {
  auto net = std::make_unique<Networks>();
  if(const char* file=std::getenv("STUDY_AGENT");file&&*file){
    observed=std::make_unique<lane::PolicyInput>();
    try{observed->load();}
    catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}
  }
  const bool session = argc == 3 && std::string(argv[2]) == "--session";
  if ((!session && argc != 2) || !net->load(argv[1])) {
    std::cerr << "输入错误：读不出网络权重文件，请检查 net.bin 和同目录的 blind.bin\n";
    return 2;
  }
  if (!session) return answer(std::cin, net.get());
  size_t bytes;
  while (std::cin >> bytes) {
    if (!bytes || bytes > 4 * 1024 * 1024 || std::cin.get() != '\n') return 2;
    std::string body(bytes, '\0');
    if (!std::cin.read(body.data(), std::streamsize(bytes))) return 2;
    std::istringstream request(std::move(body));
    if (int rc = answer(request, net.get())) return rc;
    std::puts("end");
    if (std::fflush(stdout)) return 2;
  }
  return std::cin.eof() ? 0 : 2;
}
