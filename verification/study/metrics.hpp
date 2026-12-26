#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
namespace study {
using Time=std::chrono::steady_clock;
enum Phase { INFER, GRAPH, SAMPLE, TREE, MODEL, GUARD, PHASES };
inline double elapsed(Time::time_point t) {
  return std::chrono::duration<double,std::milli>(Time::now()-t).count();
}
struct Record {
  std::array<double,PHASES> ms{};
  std::ofstream trace;
  std::vector<double> decisions;
  std::vector<int> changes, next;
  int moves=0, interventions=0;
  bool details=false, profile=false, first=false;
  uint64_t draw=0, layout=0;
};
inline thread_local Record* record=nullptr;
struct Timer {
  Phase phase;
  bool active;
  Time::time_point start;
  explicit Timer(Phase phase):phase(phase),active(record && record->profile){
    if(active)start=Time::now();
  }
  ~Timer(){if(active)record->ms[phase]+=elapsed(start);}
};
struct Digest {
  uint64_t h=14695981039346656037ull;
  void add(int x){ h=(h^uint32_t(x))*1099511628211ull; }
  template<class Array> void take(const Array& a){
    add(int(a.size()));
    for(auto x:a)add(int(x));
  }
  template<class Array> void positions(const Array& a){
    add(int(a.size()));
    for(auto p:a){add(p.x);add(p.y);add(p.z);}
  }
};
template<class Sim> inline void sample(const Sim& sim) {
  if(!record || !record->first)return;
  record->first=false;
  Digest d;
  for(int i=0;i<sim.b.n;++i)d.add(sim.d.type[i]);
  record->draw=d.h;
}
} // namespace study
