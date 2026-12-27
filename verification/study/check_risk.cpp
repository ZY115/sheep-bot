// Batch predictions for comparing the exported hazard scorer to training.
#include "screen.hpp"
#include "gpu/risk_net.hpp"
#include <filesystem>
#include <iostream>
int main(int argc,char** argv){
  if(argc!=4||std::filesystem::exists(argv[3]))return 1;
  auto net=std::make_unique<lane::RiskNet>();
  if(!net->load(argv[1]))return 2;
  std::ifstream in(argv[2],std::ios::binary);
  std::ofstream out(argv[3],std::ios::binary);
  while(in.peek()!=EOF){
    int n=0;
    in.read(reinterpret_cast<char*>(&n),4);
    if(n<2||n>64)return 3;
    std::vector<lane::RiskInputs::Row> data(n);
    if(!in.read(reinterpret_cast<char*>(data.data()),n*sizeof(data[0])))return 4;
    auto answer=net->predict(data);
    out.write(reinterpret_cast<const char*>(answer.data()),n*sizeof(answer[0]));
  }
  out.close();
  return out?0:5;
}
