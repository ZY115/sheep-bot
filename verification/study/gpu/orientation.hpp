// A fixed coordinate system selected once per episode. Its only inputs
// are the public observation and the history available at the first call.
// The transform is held by the client, never the shared inference model.
#pragma once
#include "skyline.hpp"
#include <array>
#include <numeric>
#include <tuple>
namespace lane {
struct Orientation {
  using Key=std::array<int,3>;
  struct Transform {
    int xmin=0,xmax=0,ymin=0,ymax=0,code=0;
    void apply(int& x,int& y,int inset=0)const{
      x=(code&1)?xmax-x+inset:x-xmin;
      y=(code&2)?ymax-y+inset:y-ymin;
      if(code&4)std::swap(x,y);
    }
    void move(Pos& p)const{apply(p.x,p.y);}
    int width()const{return (code&4)?ymax-ymin:xmax-xmin;}
  };
  Transform transform;
  bool initialized=false,identity=false,reset=false;
  std::vector<Key> expected;
  // These modes issue exactly one action before reobserving. A
  // continuation requires the observed history to be exactly the
  // predicted multiset including that particular action.
  void remember(const View& input,int tile){
    Key k{input.pos.at(tile).x,input.pos.at(tile).y,input.type.at(tile)};
    expected.insert(std::upper_bound(expected.begin(),expected.end(),k),k);
    initialized=true;
  }
  static std::vector<Key> past(const View& v){
    std::vector<Key> keys;
    for(size_t i=0;i<v.past.size();++i)
      keys.push_back({v.past[i].x,v.past[i].y,v.pastType[i]});
    std::sort(keys.begin(),keys.end());return keys;
  }
  // Prefer a portrait frame. Compare full geometry before using the
  // pattern of equal symbols, encoded in order of first appearance.
  // Absolute suit numbers are not a tie-breaker. Exact automorphisms
  // have no preferred representative and retain the first transform.
  static Transform choose(const View& v,int rule){
    Transform frame{10000,-10000,10000,-10000};
    auto bound=[&](auto p){
      frame.xmin=std::min(frame.xmin,p.x);frame.xmax=std::max(frame.xmax,p.x);
      frame.ymin=std::min(frame.ymin,p.y);frame.ymax=std::max(frame.ymax,p.y);
    };
    for(auto p:v.pos)bound(p);
    for(auto p:v.past)bound(p);
    std::vector<int> best;
    Transform result;
    for(int code=0;code<8;++code){
      frame.code=code;
      std::vector<std::array<int,6>> tiles;
      auto include=[&](Pos p,int mark,int pile,int kind){
        frame.move(p);
        tiles.push_back({p.y,p.x,mark,pile,-p.z,kind});
      };
      for(size_t i=0;i<v.pos.size();++i)include(v.pos[i],!v.lit[i],v.pile[i],v.type[i]);
      for(size_t i=0;i<v.past.size();++i)include(v.past[i],2,0,v.pastType[i]);
      std::stable_sort(tiles.begin(),tiles.end(),[](const auto& a,const auto& b){
        return std::lexicographical_compare(a.begin(),a.end()-1,b.begin(),b.end()-1);
      });
      std::vector<int> key{frame.width()};
      for(auto& t:tiles)key.insert(key.end(),t.begin(),t.end()-1);
      std::vector<int> names;
      for(auto& t:tiles){
        int k=t.back();
        if(k==UNKNOWN){key.push_back(-1);continue;}
        auto it=std::find(names.begin(),names.end(),k);
        int id=int(it-names.begin());
        if(it==names.end())names.push_back(k);
        key.push_back(rule==2?-id:id);
      }
      if(best.empty()||key<best){best=std::move(key);result=frame;}
    }
    return result;
  }
  bool project(const View& input,int rule,View& out,std::vector<int>& map){
    if(input.pos.empty()||input.type.size()!=input.pos.size()||input.lit.size()!=input.pos.size()||
       input.pile.size()!=input.pos.size()||input.past.size()!=input.pastType.size())return false;
    auto now=past(input);
    reset=!initialized||now.empty()||now!=expected;
    if(reset){
      // With no initial frame, an optional resume mode trusts the
      // supplied coordinates instead of inferring a new orientation.
      identity=rule==3&&!now.empty();
      if(!identity)transform=choose(input,rule);
    }
    initialized=false;
    expected=std::move(now);
    out=input;
    map.resize(out.pos.size());
    std::iota(map.begin(),map.end(),0);
    if(identity)return true;
    for(auto& p:out.pos)transform.move(p);
    for(auto& p:out.past)transform.move(p);
    for(auto& q:out.fog)transform.apply(q[0],q[1],4);
    std::sort(out.fog.begin(),out.fog.end());
    auto key=[&](int i){
      auto p=out.pos[i];
      return std::tuple(!out.lit[i],p.y,p.x,-p.z);
    };
    std::stable_sort(map.begin(),map.end(),[&](int a,int b){return key(a)<key(b);});
    auto reorder=[&](auto& field){
      auto copy=field;
      for(size_t i=0;i<map.size();++i)field[i]=copy[map[i]];
    };
    reorder(out.pos);reorder(out.type);reorder(out.lit);reorder(out.pile);
    if(input.held>=0){
      if(input.held>=int(map.size()))return false;
      out.held=int(std::find(map.begin(),map.end(),input.held)-map.begin());
    }
    return true;
  }
};
} // namespace lane
