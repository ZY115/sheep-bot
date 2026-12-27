// Verify exported public model without any label file. The validity mask
// is encoded by the nonzero probability or finite clipped log-probability.
#include "screen.hpp"
#include "flow.hpp"
#include <filesystem>
#include <iostream>
int main(int argc,char** argv){
  using namespace lane;
  if(argc!=5||std::filesystem::exists(argv[3]))return 2;
  auto net=std::make_unique<ExposureNet>();
  if(!net->read(argv[1]))return 3;
  std::ifstream data(argv[2],std::ios::binary);
  std::ofstream out(argv[3],std::ios::binary);
  int count=std::stoi(argv[4]),total=0;
  for(int site=0;site<count;++site){
    _Float16 input[6][384];
    if(!data.read(reinterpret_cast<char*>(input),sizeof(input)))return 4;
    Exposure::Rows rows;
    for(int k=0;k<6;++k){
      if(input[k][380]==0&&input[k][381]==0)continue;
      if(k!=int(rows.size()))return 5;
      auto& r=rows.emplace_back();
      std::copy_n(input[k],384,r.data());
    }
    int n=int(rows.size());total+=n;
    ExposureNet::Scores scores[6]{};
    net->evaluate(rows,scores);
    float log[6][15]{};
    for(int j=0;j<n;++j){
      auto s=ExposureNet::utility(scores[j]);
      std::copy_n(scores[j].data(),8,log[j]);std::copy_n(s.data(),7,log[j]+8);
    }
    out.write(reinterpret_cast<const char*>(log),sizeof(log));
  }
  out.close();
  std::cout<<count<<" observations "<<total<<" decisions\n";
  return out?0:6;
}
