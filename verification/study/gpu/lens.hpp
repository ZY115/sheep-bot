// Canonicalize a public observation. All translations are internal to
// evaluation. Responses keep the original image indices. No screen or
// device access. The estimator was trained on an 8 by 8 cell footprint.
#pragma once
#include "skyline.hpp"
#include <bit>
#include <cstdint>
namespace lane {
struct Lens {
  static std::pair<int,int> shift(const View& v){
    int left=1000,right=-1000,top=1000;
    auto visit=[&](const Pos& p){
      left=std::min(left,p.x);right=std::max(right,p.x);top=std::min(top,p.y);
    };
    for(auto p:v.past)visit(p);
    for(size_t i=0;i<v.pos.size();++i)if(v.lit[i])visit(v.pos[i]);
    // The principal horizontal axis is x=28 in training coordinates.
    // Translate wide, approximately symmetric boards only. Do not infer
    // any missing cards from the size of the board.
    int dx=0,dy=0;
    if(right-left>=32&&right-left<=64&&std::abs(56-left-right)<=24)
      dx=4*int(std::round((56-left-right)*.125));
    if(top<0&&top>=-12&&top%4==0)dy=-top;
    return {dx,dy};
  }
  static void translate(View& v,int dx,int dy){
    for(auto& p:v.pos){p.x+=dx;p.y+=dy;}
    for(auto& p:v.past){p.x+=dx;p.y+=dy;}
    for(auto& p:v.fog){p[0]+=dx;p[1]+=dy;}
  }
  // Compute area from the union, never sum overlapping blockers.
  static std::uint64_t coverage(const View& v,int i){
    auto p=v.pos[i];
    std::uint64_t mask=0;
    for(auto q:v.pos)if(q.z>p.z&&Board::overlap(p,q)){
      int l=std::max(0,q.x-p.x),r=std::min(8,8+q.x-p.x);
      std::uint64_t run=((1u<<(r-l))-1)<<l;
      for(int y=std::max(0,q.y-p.y);y<std::min(8,8+q.y-p.y);++y)mask|=run<<(8*y);
    }
    return mask;
  }
  static void mark(View& v,const Pos& p,std::uint64_t mask){
    for(int dx:{0,4})for(int dy:{0,4}){
      constexpr std::uint64_t quarter=0x0f0f0f0full;
      if(mask&(quarter<<(dy*8+dx)))continue;
      std::array<int,2> q={p.x+dx,p.y+dy};
      if(std::find(v.fog.begin(),v.fog.end(),q)==v.fog.end())v.fog.push_back(q);
    }
  }
  static bool project(const View& v,int flags,bool partial,View& out,std::vector<int>& ids){
    if(v.pos.size()!=v.lit.size()||v.pos.size()!=v.pile.size()||v.pos.size()!=v.type.size())return false;
    out=v;
    out.pos.clear();out.type.clear();out.pile.clear();out.lit.clear();ids.clear();
    for(int i=0;i<int(v.pos.size());++i){
      bool unknown=v.type[i]==UNKNOWN;
      if(unknown&&(v.lit[i]||!partial))return false;
      if(unknown||(!v.lit[i]&&(flags&2))){
        const auto mask=coverage(v,i);
        if(unknown||std::popcount(mask)>38){
          mark(out,v.pos[i],mask);
          continue;
        }
      }
      ids.push_back(i);out.pos.push_back(v.pos[i]);out.type.push_back(v.type[i]);
      out.lit.push_back(v.lit[i]);out.pile.push_back(v.pile[i]);
    }
    if(flags&1){auto [dx,dy]=shift(out);translate(out,dx,dy);}
    return true;
  }
};
} // namespace lane
