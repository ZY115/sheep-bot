#pragma once
namespace heights {
inline int option(const char* name,int value,int lo,int hi){
  int setting=roots::parameter(name,value);
  if(setting<lo||setting>hi)throw std::runtime_error("height setting");
  return setting;
}
inline const int radius=option("STUDY_RANGE",1,1,5),sigma=option("STUDY_SIGMA",30,5,100);
inline const bool floor=option("STUDY_FLOOR",0,0,1),reuse=option("STUDY_REUSE",1,0,1);
inline thread_local bool warm=false;
} // namespace heights
