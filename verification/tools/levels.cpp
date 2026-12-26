// 离线制牌，仅链接基线的发牌器。每个文件的真值不传入决策接口。
#include <iostream>
#include "levels.hpp"
using namespace sheep;
int main() {
  std::string rule; int seed, types;
  while (std::cin >> seed >> types >> rule) {
    Rng r{uint64_t(seed)};
    Level L=makeLevel(r, types);
    if(rule=="regular")dealReal(L,r,10);
    else if(rule=="mixed" || rule=="othermixed")dealMixed(L,r);
    else dealEven(L,r);
    std::cout<<seed<<' '<<L.b.n;
    for(int i=0;i<L.b.n;i++){
      const auto &p=L.b.pos[i];
      std::cout<<' '<<p.x<<' '<<p.y<<' '<<p.z<<' '<<L.type[i]<<' '<<L.b.height[i];
    }
    std::cout<<'\n';
  }
}
