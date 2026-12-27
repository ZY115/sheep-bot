// Compare only public features between PyTorch and the native C++ head.
#include "screen.hpp"
#include "gpu/switch_model.hpp"
#include <filesystem>
#include <iostream>

int main(int argc,char** argv){
  if(argc!=5||std::filesystem::exists(argv[3]))return 2;
  lane::SwitchModel model;
  if(!model.read(argv[1]))return 3;
  std::ifstream src(argv[2],std::ios::binary);
  std::ofstream out(argv[3],std::ios::binary);
  _Float16 data[5][320];
  lane::BranchFeatures::Row row;
  int seen=0,limit=std::stoi(argv[4]);
  while(seen<limit&&src.read(reinterpret_cast<char*>(data),sizeof data)){
    for(int k=0;k<320;++k)row[k]=float(data[0][k]);
    auto ref=model.encode(row);
    for(int j=1;j<5;++j){
      for(int k=0;k<320;++k)row[k]=float(data[j][k]);
      auto raw=model.predict(ref,row);
      auto compare=lane::SwitchModel::stats(raw);
      out.write(reinterpret_cast<const char*>(raw.data()),sizeof raw);
      out.write(reinterpret_cast<const char*>(compare.data()),sizeof compare);
    }
    ++seen;
  }
  out.close();
  std::cout<<seen<<" public comparisons\n";
  return out&&seen==limit?0:4;
}
