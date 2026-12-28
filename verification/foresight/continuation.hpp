// Training continuation only. No references to decks or to physical tile identities.
#pragma once
#include "observe.hpp"
#include "guess.hpp"
#include "tree.hpp"
#include "gpu/observed.hpp"

namespace foresight {
inline sheep::View makeInput(const Seen& s,std::vector<int>& index){
    sheep::View v;
    v.bar.assign(s.bar,s.bar+s.n);
    for(int i=0;i<s.count;i++){
        auto t=s.tiles[i];
        // Represent the virtual shelf separately from the main board.
        v.pos.push_back({t.x>=1000?4+(t.x-1000):int(t.x),t.x>=1000?104:int(t.y),t.z});
        v.lit.push_back(t.lit);v.type.push_back(t.k);v.pile.push_back(t.pile);index.push_back(i);
    }
    int sp=0;
    for(int k=0;k<s.kinds;k++){
        v.cleared[k]=s.cleared[k];
        for(int j=0;j<s.out[k];j++,sp++){
            v.pos.push_back({4+12*sp,88,1000});
            v.lit.push_back(true);v.type.push_back(k);v.pile.push_back(-1);index.push_back(-1-k);
        }
    }
    for(int i=0;i<s.past;i++){
        auto c=s.history[i];v.past.push_back({c.x,c.y,c.z});v.pastType.push_back(c.k);
    }
    v.last=s.last;v.lastType=s.lastType();
    return v;
}

struct Order {
    std::vector<int> list;
    std::vector<float> prob;
    int begin=Fail;
};

inline bool tapPossible(const Seen& s){
    if(s.n<6)return true;
    for(int i=0;i<s.count;i++)if(s.tiles[i].lit&&s.held!=i&&s.hit(i))return true;
    for(int k=0;k<s.kinds;k++)if(s.out[k]&&s.heldCount(k)==2)return true;
    return false;
}
inline int seventh(const Seen& s){
    float best=-1e9f;int ans=Fail;
    for(int i=0;i<s.count;i++)if(s.tiles[i].lit&&s.tiles[i].x<1000&&!s.hit(i)){
        int b[7];std::copy_n(s.bar,s.n,b);int n=s.n;
        sheep::insertBar(b,n,s.kind(i));
        float score=0;
        for(int k=0;k<s.kinds;k++){
            int a=int(std::count(b+3,b+7,k)),f=int(std::count(b,b+3,k));
            for(int j=0;j<s.count;j++)if(i!=j&&s.tiles[j].x<1000&&s.tiles[j].lit&&s.kind(j)==k)++f;
            score+=4*(a==2&&f)+1.5f*(a==1&&f>=2)+.5f*(a==2)+.15f*(a&&f);
        }
        score+=.08f*(s.tiles[i].pile>0);
        if(score>best){best=score;ans=R+i;}
    }
    return ans;
}
inline int rescue(const Seen& s){
    if(s.stock&Move)return M;
    if((s.stock&Undo)&&s.last>=0){
        if(!(s.stock&Mix)||s.pairCount()<=1||s.heldCount(s.lastType())!=2)return U;
    }
    if(s.stock&Mix)return S;
    if(s.stock&Life)return seventh(s);
    return Fail;
}
struct Continue {
    lane::PolicyInput model;
    void load(){model.load();}
    Order rank(const Seen& s)const{
        Order out;
        if(!tapPossible(s)){out.begin=rescue(s);return out;}
        std::vector<int> index;
        auto v=makeInput(s,index);
        std::vector<sheep::Candidate> ranked;
        if(model.flow.rank(v,s.kinds,model,ranked)){
            for(auto& c:ranked){
                int i=index[c.tile];
                if((i>=0&&i==s.held)||std::find(out.list.begin(),out.list.end(),i)!=out.list.end())continue;
                out.list.push_back(i);out.prob.push_back(float(c.prior));
            }
        }
        if(out.list.empty()){
            for(int i=0;i<s.count;i++)if(s.tiles[i].lit&&(s.n<6||s.hit(i))&&i!=s.held)out.list.push_back(i);
            for(int k=0;k<s.kinds;k++)if(s.out[k]&&(s.n<6||s.heldCount(k)==2))out.list.push_back(-1-k);
            if(out.list.empty()&&s.held>=0&&s.n<6)out.list.push_back(s.held);
        }
        if(!out.list.empty())out.begin=out.list.front();
        return out;
    }
};
} // namespace foresight
