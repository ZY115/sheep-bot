"""基线去掉旧项目对固定形状发牌规则的判断。保留三张一组、同层聚集强弱和牌堆形状估计。"""
from pathlib import Path
import shutil,sys
def modify(src,out):
    out.mkdir(exist_ok=False,parents=True)
    for h in src.glob("*.hpp"):
        shutil.copy2(h,out/h.name)
    t=out/'tree.hpp'
    s=t.read_text()
    i=s.index('  law.few = 0;',s.index('inline double neat('))
    j=s.index('// 每一副各抽一个图案种数',i)
    s=s[:i]+'''  // 对照用，去除固定发牌假设。
  law = {};
  law.nominal=types;
  real=false;
  if (gs.empty() || gs[0].s.mixed) return 0.;
  float low=9.f;
  Rng r(seed);
  for (const auto& g:gs) {
    auto seen=Dealer::seenIn(g,types);
    if (!seen.kind.empty()) low=std::min(low,Dealer::mess(seen,r));
  }
  return std::clamp((.85-double(low))/.16,0.,1.);
}
'''+s[j:]
    t.write_text(s)
    h=out/'guess.hpp'
    s=h.read_text()
    i=s.index('  seen.sort(); Rng r(all.size());')
    j=s.index('\n',s.index('  s.gain = std::max(double(seen.real',i))
    s=s[:i]+'''  seen.sort(); Rng r(all.size());
  s.gain = 0.65*double(seen.chaos(6,r))-double(seen.cost());'''+s[j:]
    h.write_text(s)
if __name__=="__main__":modify(Path(sys.argv[1]),Path(sys.argv[2]))
