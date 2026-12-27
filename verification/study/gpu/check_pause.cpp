// Re-read held-out synthetic features. Do not run the simulator or use labels.
#include "core.hpp"
#include "pause.hpp"
#include <filesystem>

int main(int argc,char** argv){
  if(argc!=5||std::filesystem::exists(argv[3]))return 2;
  const int count=std::stoi(argv[4]);
  lane::Pause::Net model;
  if(count<=0||!model.load(argv[1]))return 3;
  std::ifstream f(argv[2],std::ios::binary);
  std::ofstream out(argv[3],std::ios::binary);
  for(int i=0;i<count;++i){
    _Float16 x[128];lane::Pause::Row row;
    f.seekg(36,std::ios::cur);
    if(!f.read(reinterpret_cast<char*>(x),sizeof(x)))return 4;
    for(int k=0;k<128;++k)row[k]=x[k];
    auto values=model.predict(row);
    out.write(reinterpret_cast<const char*>(values.data()),5*sizeof(float));
  }
  out.close();
  return out?0:5;
}
