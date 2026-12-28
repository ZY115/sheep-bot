// Shared by the player and the training judge. Only already observed information.
#pragma once
#include <array>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "../joint/frontier.hpp"

namespace foresight {
using joint::Move;using joint::Undo;using joint::Mix;using joint::Life;
using joint::M;using joint::U;using joint::S;using joint::R;
constexpr int Fail=-999;
constexpr int Max=360, Types=24;
inline void check(bool ok,const char* desc){ if(!ok)throw std::logic_error(desc); }
struct Tile {int16_t x,y,z,k,pile,lit;};
struct Past {int16_t x,y,z,k;};
struct Seen {
    int count=0,kinds=0,past=0,n=0,stock=0,mixed=0,held=-1,last=-1;
    int bar[7]{},cleared[Types]{},out[Types]{};
    Tile tiles[Max];
    Past history[Max];
    int kind(int a)const{return a>=0?tiles[a>=R?a-R:a].k:-1-a;}
    int heldCount(int k)const{return int(std::count(bar,bar+n,k));}
    int pairCount()const{
        int result=0;
        for(int i=1;i<n;i++)result+=bar[i-1]==bar[i];
        return result;
    }
    int lastType()const{return last>=0?history[last].k:-1;}
    bool hit(int i)const{return heldCount(kind(i))==2;}
    void encode(std::vector<int16_t>& a)const{
        a.clear();
        for(int v:{count,kinds,past,n,stock,mixed,held,lastType(),last>=0?int(history[last].x):0,last>=0?int(history[last].y):0})
            a.push_back(v);
        a.insert(a.end(),bar,bar+n);a.insert(a.end(),cleared,cleared+kinds);a.insert(a.end(),out,out+kinds);
        for(int i=0;i<count;i++){
            auto t=tiles[i];a.insert(a.end(),{t.x,t.y,t.z,t.k,t.pile,t.lit});
        }
    }
};
} // namespace foresight
