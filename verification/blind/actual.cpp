// 从匿名的局面和实际点击计算两组预测。实机后续图案保留在 Python 计分端。
#include "previous.hpp"
#include <iostream>
int main(){
 int step,k,x,n;
 while(std::cin>>step>>k>>x>>n){
    View v;Pos q;int t,m,lit;
    while(n-->0){
      std::cin>>q.x>>q.y>>q.z>>t>>m>>lit;
      v.pos.push_back(q);v.type.push_back(t);v.pile.push_back(m);v.lit.push_back(lit);
    }
    std::cin>>n;
    while(n-->0){
      std::cin>>q.x>>q.y>>q.z>>t;
      v.past.push_back(q);v.pastType.push_back(t);
      if(t>=0)++v.cleared[t];
    }
    std::cin>>n;
    while(n-->0){std::cin>>t;v.bar.push_back(t);--v.cleared[t];}
    std::cin>>v.last>>v.lastType>>v.held>>n;
    while(n-->0){int a,b;std::cin>>a>>b;v.fog.push_back({a,b});}
    assert(std::cin && v.lit[x] && k<=17);
    Context c(v,std::max(15,k)+1);
    assert(c.distinct==k);
    auto old=predict(v,x,k,BELIEF),next=frontier::predict(v,c,x,k);
    std::cout<<step<<std::setprecision(12);
    for(auto& dist:{old,next})for(int i=0;i<=k;i++)std::cout<<' '<<dist[i];
    std::cout<<'\n';
 }
}
