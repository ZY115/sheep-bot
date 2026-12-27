// Input contains only public labels and *visible* predecessor masks.
// Output action IDs refer to those rows, never to the hidden deck.
#include "screen.hpp"
#include "gpu/double_draw.hpp"
#include <iostream>
#include <numeric>
#include <vector>
using D=lane::DoubleDraw;
using G=lane::Frontier;
int main(){
  int n,k,d,bonus,mode;
  while(std::cin>>n>>k>>d>>bonus>>mode){
    if(n<1||n+d>64||k<1||k>lane::K||d<0||d>4||bonus<0||bonus>400||mode<0||mode>4)return 1;
    int seen[lane::K]{},w[lane::K]{},length[64]{};
    G g;
    g.size=n;g.horizon=2;g.limit=100000;
    for(int t=0;t<k;++t){
      if(!(std::cin>>g.bar[t]>>seen[t])||g.bar[t]<0||g.bar[t]>2||
         seen[t]<g.bar[t]||seen[t]>288)return 2;
      g.occupied+=g.bar[t];
      int debt=(3-seen[t]%3)%3;
      w[t]=mode==1?std::max({1,debt,16-seen[t]}):
           mode==2?1+2*debt:mode==4?std::max({2,debt,18-seen[t]}):1;
    }
    std::vector<int> visible;
    for(int j=0;j<n;++j){
      int label,pile;
      G::Set parents;
      if(!(std::cin>>label>>pile>>parents)||label<0||label>=k||pile<0||pile>288||
         (parents>>j)||(pile&&parents))return 3;
      g.add(j,label,parents);length[j]=pile;
      if(!parents)visible.push_back(j);
    }
    if(g.occupied>=7)return 4;
    std::cout<<g.solve(0,g.occupied,2)<<" "<<g.exhausted;
    for(int j:visible){
      D test(g,k,length,w,d,mode==3?1:mode==4?6:0,bonus,5000000);
      auto score=test.first(j);
      std::cout<<" "<<j<<" "<<score<<" "<<test.denominator()<<" "<<test.nodes<<" "<<test.stopped;
    }
    std::cout<<std::endl;
  }
  return std::cin.eof()?0:5;
}
