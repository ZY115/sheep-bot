// Offline sensor treatments only. Match the standard visibility test first,
// then optionally recognize a full, unobstructed 4 x 4 quadrant. No access
// to tile faces or the player's choice. Bit order TL, TR, BL, BR.
#pragma once
#include <bit>
#include <cstdlib>
#include <stdexcept>
namespace survey {
inline int profile(){
  const char* value=std::getenv("STUDY_QUADRANTS");
  int mode=value&&*value?std::stoi(value):0;
  if(mode<0||mode>16)throw std::runtime_error("invalid virtual sensor");
  return mode;
}
inline int permission(int mode,int board){
  if(mode!=16)return mode;
  auto x=(unsigned(board)+13u)*0x9e3779b9u;
  // Keep the profile stable for the whole game, including resets.
  int k=int(x>>29);
  return k<2?0:k>=6?15:((x>>20)&15u);
}
inline bool revealed(const sheep::Board& b,int i,const std::vector<char>& gone,int code){
  if(!code)return b.visible(i,gone)>=sheep::SEEN;
  uint64_t area=0;
  for(int j:b.above[i])if(!gone[j])area|=b.mask(b.pos[j],b.pos[i]);
  int covered=std::popcount(area);
  if(covered<=38)return true;
  if(covered>48)return false;
  for(int d=0;d<4;++d)if(code&(1<<d)){
    auto q=0x0f0f0f0full<<((d&1)*4+(d>>1)*32);
    if(!(area&q))return true;
  }
  return false;
}
} // namespace survey
