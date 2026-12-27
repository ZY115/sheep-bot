// Check the exported projection models on synthetic observation features.
// The CPU evaluator reads only the 192 student columns from each record.
#include "height.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
int main(int argc,char**argv){
  if(argc!=6||std::filesystem::exists(argv[2]))return 1;
  const std::string prefix=argv[1];
  std::ifstream frames(prefix+".states",std::ios::binary),data(prefix+".options",std::ios::binary);
  std::ofstream out(argv[2],std::ios::binary);
  lane::Height adjust;
  lane::Player net{};
  int count=std::stoi(argv[3]);
  if(!adjust.load(argv[4])||!net.load(argv[5]))return 2;
  int choices=0;
  for(int z=0;z<count;++z){
    int header[4]={};
    if(!frames.read(reinterpret_cast<char*>(header),sizeof header))return 3;
    const int n=header[2];
    if(n<2||n>64)return 4;
    std::vector<lane::Moments> rows(n);
    float pool[128]={},saved[64*64],scores[64];
    for(int j=0;j<n;++j){
      _Float16 x[192];
      if(!data.read(reinterpret_cast<char*>(x),sizeof x))return 5;
      data.seekg(128*2,std::ios::cur);
      auto* obs=rows[j].sum;
      for(int i=0;i<192;++i)obs[i]=float(x[i]);
      scores[j]=net.evaluate(obs,pool,saved+j*64,obs+128);
    }
    net.rescore(pool,saved,scores,n);
    adjust.correct(rows,2,1.f);
    for(int j=0;j<n;++j){
      out.write(reinterpret_cast<char*>(rows[j].sum),128*4);
      out.write(reinterpret_cast<char*>(&scores[j]),4);
    }
    choices+=n;
    if(!out)return 6;
  }
  std::cout<<count<<" frames "<<choices<<" choices"<<std::endl;
}
