// Audit the native ranker without reading any rollout outcomes.
// Rows not belonging to the shortlist are all zero, and only those rows.
#include "screen.hpp"
#include "flow.hpp"
#include <filesystem>
#include <iostream>
int main(int argc,char** argv){
  using namespace lane;
  if(argc!=5||std::filesystem::exists(argv[3]))return 2;
  auto net=std::make_unique<PivotNet>();
  if(!net->load(argv[1]))return 3;
  std::ifstream data(argv[2],std::ios::binary);
  std::ofstream out(argv[3],std::ios::binary);
  int count=std::stoi(argv[4]),total=0;
  if(count<=0||!out)return 4;
  for(int t=0;t<count;++t){
    _Float16 input[3][256];
    if(!data.read(reinterpret_cast<char*>(input),sizeof(input)))return 5;
    Proposals p;
    for(int j=0;j<3;++j){
      if(!input[j][227]&&!input[j][228]&&!input[j][229])continue;
      if(j!=p.size++)return 6;
      std::copy_n(input[j],256,p.values[j]);
    }
    total+=p.size;
    auto scores=net->predict(p);
    static_assert(sizeof(scores)==18*sizeof(float));
    out.write(reinterpret_cast<const char*>(&scores),sizeof(scores));
  }
  out.close();
  std::cout<<count<<" cases "<<total<<" choices\n";
  return out?0:7;
}
