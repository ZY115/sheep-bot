// Check recurrent predictions on already public feature rows only.
#include "screen.hpp"
#include "observed.hpp"
#include "batch.hpp"
#include <fcntl.h>
#include <io.h>
#include <iostream>

using B=lane::BatchPlanner;
int main(int argc,char** argv){
  B example;
  B::Best best;
  example.credit=500;
  example.consider(best,2,B::Outcome{.999f,0,0,0,.001f,0});
  if(best.selected!=1)return 10;
  example.consider(best,3,B::Outcome{.9993f,0,0,0,.0007f,0});
  if(best.selected!=3)return 11;
  example.consider(best,4,B::Outcome{.997f,0,0,0,.003f,0});
  if(best.selected!=3)return 12;
  if(argc!=2)return 1;
  B::Net net;
  if(!net.read(argv[1]))return 2;
  _setmode(_fileno(stdin),_O_BINARY);
  _setmode(_fileno(stdout),_O_BINARY);
  std::int32_t n;
  while(std::cin.read(reinterpret_cast<char*>(&n),sizeof(n))){
    if(n<1||n>5)return 3;
    B::Hidden state{};
    B::Best results[9]{};
    B::Row row;
    for(int i=0;i<n;++i){
      if(!std::cin.read(reinterpret_cast<char*>(row.data()),sizeof(row)))return 4;
      auto v=net.forward(state,row);
      std::cout.write(reinterpret_cast<const char*>(v.data()),sizeof(v));
      int j=0;
      for(int rebate:{0,50,100})for(int cost:{100,500,2500}){
        B config;config.rebate=rebate;config.credit=cost;
        config.consider(results[j++],i+2,v);
      }
    }
    for(auto& r:results)
      std::cout.write(reinterpret_cast<const char*>(&r.selected),sizeof(r.selected));
  }
  return std::cin.eof()&&!std::cin.gcount()&&std::cout?0:5;
}
