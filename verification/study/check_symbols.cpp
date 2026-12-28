// Read exported public half-precision rows. No simulator or outcome loader.
#include "screen.hpp"
#include "gpu/symbol_net.hpp"
#include <filesystem>
int main(int argc,char** argv){
  if(argc!=6)return 2;
  namespace fs=std::filesystem;
  auto net=std::make_unique<anticipate::SymbolNet>();
  if(!net->load(argv[1])||fs::exists(argv[3]))return 3;
  fs::path src=argv[2];
  std::ifstream rows(src/"rows",std::ios::binary),index(src/"index",std::ios::binary);
  std::ofstream out(argv[3],std::ios::binary);
  static_assert(sizeof(_Float16)==2&&sizeof(int)==4);
  int count=std::stoi(argv[4]),stride=std::stoi(argv[5]);
  if(count<1||stride<1)return 4;
  for(int k=0;k<count;++k){
    int meta[8];
    if(!index.read(reinterpret_cast<char*>(meta),sizeof meta)||meta[2]<2||meta[2]>20)return 5;
    if(k%stride){rows.seekg(260*meta[2],std::ios_base::cur);continue;}
    anticipate::Symbols input;
    input.rows.resize(meta[2]);
    for(auto& row:input.rows){
      _Float16 values[128];
      rows.seekg(4,std::ios_base::cur);
      if(!rows.read(reinterpret_cast<char*>(values),sizeof values))return 6;
      for(int j=0;j<128;++j)row[j]=float(values[j]);
    }
    auto p=net->predict(input);
    float data[42]={float(p.count),float(p.lit)};
    for(int t=0;t<meta[2];++t){data[2+2*t]=float(p.fresh[t]);data[3+2*t]=float(p.bright[t]);}
    out.write(reinterpret_cast<char*>(data),sizeof data);
  }
  out.close();
  return out?0:7;
}
