// Exhaust the ordered-tray cases independently of State::push and State::strip.
#include "window.hpp"
#include <iostream>

namespace {
using namespace movement;
struct Diagram {
    std::vector<int> tray;
    std::array<int,Types> spare{};
    int groups=0;
    bool paid=false;
    void tap(int t){
        const int n=std::count(tray.begin(),tray.end(),t);
        if(n==2){
            tray.erase(std::remove(tray.begin(),tray.end(),t),tray.end());
            ++groups;
        }else{
            auto r=std::find(tray.begin(),tray.end(),t);
            tray.insert(n==0?tray.end():std::next(r),t);
        }
    }
    void move(){
        check(!paid&&tray.size()>=3,"bad test");
        for(int i=0;i<3;i++)++spare[tray[i]];
        tray.erase(tray.begin(),tray.begin()+3);
        paid=true;
    }
    void verify(const State& s)const{
        check(s.n==int(tray.size())&&s.live==0&&s.landed==groups,"result size");
        check(!(s.stock&Move)==paid,"move cost");
        check(std::equal(tray.begin(),tray.end(),s.tray),"tray order");
        check(std::equal(spare.begin(),spare.end(),s.spare),"reserve multiplicities");
        for(int t=0;t<Types;t++)check(std::count(tray.begin(),tray.end(),t)==s.cnt[t],"counts");
    }
};

int cases=0,same=0,changed=0,saved=0;
void examine(const Diagram& before,int kinds){
    const int n=int(before.tray.size());
    for(int t=0;t<=kinds;t++){
        if(n==6&&std::count(before.tray.begin(),before.tray.end(),t)!=2)continue;
        Graph g;State initial;
        g.count=1;g.main=1;g.kinds=kinds+1;
        initial.live=1;initial.stock=Move|Undo;
        initial.face[0]=t;initial.n=n;
        std::copy(before.tray.begin(),before.tray.end(),initial.tray);
        for(int k:before.tray)++initial.cnt[k];
        State after=initial;g.advance(after,M);
        Comparison q(g,initial,after,0);
        Diagram early=before,later=before;
        early.move();early.tap(t);
        later.tap(t);if(later.tray.size()>=3)later.move();
        early.verify(q.now);later.verify(q.later);
        check(q.mayDefer==later.paid,"defer");
        bool match=early.spare==later.spare&&early.tray==later.tray&&later.paid&&early.groups==later.groups;
        check(match==q.same,"equivalence");
        check(q.now.last==(early.groups?-1:0),"undo after moving");
        check(q.later.last==-1,"undo after deferred move or hit");
        ++cases;
        same+=match;changed+=q.early.score()!=q.late.score();saved+=!later.paid;
    }
}

void enumerate(Diagram root,int k){
    if(root.tray.size()>=3)examine(root,k);
    // Renaming a face does not affect any transition. Equal kinds form one
    // contiguous block of size one or two, so enumerate compositions of n.
    for(int i=1;i<=2;i++){
        root.tray.push_back(k);
        if(root.tray.size()<=6)enumerate(root,k+1);
    }
}
}

int main(){
    try{
        enumerate({},0);
        std::cout<<cases<<" equivalence classes, "<<same<<" commuting, "
                 <<changed<<" different scores, "<<saved<<" defer after a clear\n";
        return 0;
    }catch(const std::exception& e){
        std::cerr<<e.what()<<'\n';return 1;
    }
}
