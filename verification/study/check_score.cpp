// Verify the exported CPU actor on ragged candidate lists from training.
// Invoke with gpu/check_score.py. No board truth or student targets are read.
#include "screen.hpp"
#include "gpu/flow.hpp"
#include <fstream>
#include <iostream>
#include <filesystem>
using namespace sheep;

int main(int argc,char** argv){
  if((argc<4||argc>6)||std::filesystem::exists(argv[3]))return 1;
  lane::Messages attention;
  if(argc==5&&!attention.load(argv[4]))return 6;
  lane::Player model{};
  if(!model.load(argv[1]))return 2;
  lane::Player partner{};
  lane::Router router{};
  const bool fixed=argc==6&&!std::strcmp(argv[5],"--fixed");
  if(argc==6&&(!model.capacity||!partner.load(argv[4])||partner.tactical||
               !partner.publicInputs||(!fixed&&!router.load(argv[5]))))return 8;
  std::ifstream in(argv[2],std::ios::binary);
  std::ofstream out(argv[3],std::ios::binary);
  const int dim=model.district?256:model.tactical?224:model.publicInputs?192:model.plus?128:80;
  int n=0,cases=0,total=0;
  while(in.peek()!=EOF){
    in.read(reinterpret_cast<char*>(&n),4);
    if(!in||n<1||n>64)return 3;
    std::vector<lane::Moments> rows(n);
    for(auto& row:rows){
      in.read(reinterpret_cast<char*>(row.sum),std::min(dim,192)*4);
      if(dim>192)in.read(reinterpret_cast<char*>(row.proof),sizeof row.proof);
      if(dim>224)in.read(reinterpret_cast<char*>(row.neighbors),sizeof row.neighbors);
    }
    lane::Links edges;
    if(argc==5){
      edges.edge.resize(n);
      for(auto& r:edges.edge){
        in.read(reinterpret_cast<char*>(r.data()),n);
        if(*std::max_element(r.begin(),r.end())>128)return 7;
      }
    }
    if(!in)return 4;
    auto logits=lane::Flow::score(model,rows,argc==5?&attention:nullptr,&edges);
    if(fixed){
      auto second=lane::Flow::score(partner,rows);
      lane::Flow::scale(logits,1.,0);
      lane::Flow::scale(second,1.,0);
      for(int i=0;i<n;++i)logits[i]=float((logits[i]+.5*second[i])/1.5);
    }else if(argc==6)router.blend(rows,logits,lane::Flow::score(partner,rows));
    out.write(reinterpret_cast<char*>(logits.data()),4*n);
    ++cases;total+=n;
  }
  out.close();
  std::cout<<dim<<" columns, "<<cases<<" states, "<<total<<" logits\n";
  return cases&&out?0:5;
}
