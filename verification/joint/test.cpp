// Native transition checks. No access to the simulator's true deck.
#include "frontier.hpp"
#include <cassert>
#include <cstdio>
using namespace joint;
static void put(State& s,int i,int t){s.live|=bit(i);s.face[i]=t;}
int main(){
    {
        Graph g;State s;
        g.kinds=8;g.main=7;g.link(0,1);g.link(0,2);
        put(s,0,5);put(s,1,4);put(s,2,3);
        s.stock=15;
        for(int i=0;i<5;i++)s.push(i);
        assert(g.bright(s)==bit(0));
        g.advance(s,0);assert(s.n==6&&s.last==0&&g.bright(s)==6);
        auto undo=s;
        g.advance(undo,U);
        assert(undo.n==5&&undo.held==0&&g.bright(undo)==1&&undo.stock==13&&undo.past==0);
        g.advance(undo,S);
        assert(undo.held==-1&&undo.stock==9&&undo.mixed&&undo.n==5);
        g.advance(s,M);
        assert(s.n==3&&s.tray[0]==3&&s.spare[0]&&s.spare[1]&&s.spare[2]&&s.stock==14);
        g.advance(s,-2);
        assert(s.n==4&&!s.spare[1]&&s.last==-1);
    }
    {
        Graph g;State s;
        g.main=31;g.kinds=7;s.stock=Life;
        for(int i=0;i<6;i++)s.push(i);
        put(s,0,1);
        s.spare[2]=1;s.spare[6]=1;
        g.advance(s,R+0);
        assert(s.n==4&&s.tray[0]==2&&s.cover[0]==0&&s.cover[1]==1&&s.cover[2]==1);
        assert(!s.stock&&!s.table(6)&&s.table(1)==2);
        g.advance(s,65);
        assert(s.n==5&&s.table(6)==1&&s.table(1)==1&&s.table(2)==0);
        assert(s.buried[1]==-1);
    }
    {
        Graph g;State s;
        s.push(3);s.push(1);s.push(3);put(s,0,3);g.main=1;
        g.advance(s,0);
        assert(s.n==1&&s.tray[0]==1&&s.landed==1&&s.last==-1&&!s.live);
    }
    static_assert(sizeof(int16_t)==2);
    std::puts("native transitions OK");
}
