#include "screen.hpp"
#include "gpu/contrast.hpp"
#include <iostream>

int main(int argc,char** argv){
  using T=lane::Direction;
  if(argc!=4)return 1;
  T model;
  if(!model.read(argv[1]))return 2;
  std::ifstream data(argv[2],std::ios::binary);
  std::ofstream result(argv[3],std::ios::binary);
  T::Row x,y;
  int rows=0;
  while(data.read(reinterpret_cast<char*>(x.data()),sizeof x)){
    if(!data.read(reinterpret_cast<char*>(y.data()),sizeof y))return 3;
    auto a=T::reduce(x);
    auto b=T::reduce(y);
    float f=model.evaluate(a,b);
    result.write(reinterpret_cast<const char*>(&f),4);
    result.write(reinterpret_cast<const char*>(a.data()),sizeof a);
    result.write(reinterpret_cast<const char*>(b.data()),sizeof b);
    ++rows;
  }
  result.close();
  if(!rows||!result||!data.eof()||data.gcount())return 4;
  std::cout<<rows<<" action pairs evaluated"<<std::endl;
}
