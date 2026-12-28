// Hold a public root fixed and change only hypothetical hidden assignments
// and shuffle outcomes. Judge-side work. None of the following assignments is
// exposed to the ranker before the corresponding top is actually uncovered.
#include "trajectory.hpp"

namespace expansion {
constexpr int Replicas=8;

struct Counts {
    int groups=0,contacts=0,after=0,early=0,revive=0;
};
inline void randomize(World& w,uint32_t seed,bool local){
    std::mt19937 stream(seed);
    std::vector<int> ids;
    for(int i:w.deck->high)if(!w.gone[i]&&!w.known[i])ids.push_back(i);
    int window=local?14:Max;
    for(int j=0;j<int(ids.size());j+=window){
        int end=std::min(int(ids.size()),j+window);
        for(int k=end-1;k>j;k--){
            int next=j+int(stream()%unsigned(k-j+1));
            std::swap(w.color[ids[k]],w.color[ids[next]]);
        }
    }
}

inline void mix(World& w,uint32_t seed){
    // Each branch uses the same independent random priority per physical
    // position. Removing a card restricts the same permutation to survivors.
    std::mt19937 stream(seed);
    std::vector<std::pair<uint32_t,int>> rank;
    for(int i=0;i<w.deck->n;i++){
        uint32_t r=stream();
        if(!w.gone[i])rank.emplace_back(r,int(rank.size()));
    }
    std::sort(rank.begin(),rank.end());
    int order[Max];
    for(int j=0;j<int(rank.size());j++)order[j]=rank[j].second;
    w.use(S,order);
}
Span follow(const Mentor& model,const World& parent,const Mapping& roots,int a,uint32_t seed,Stats& total){
    World w=parent;
    Timeline path;
    Seen s;Mapping ids=roots;
    while(w.left()){
        if(a==Fail)break;
        path.add(w,a);
        if(a==S)mix(w,seed);
        else w.play(a,ids);
        if(!w.left())break;
        w.observe(s,ids);
        auto o=model.rank(s);a=proposed(s,o);
    }
    total.decisions+=path.count;
    w.audit();
    return path.label(0,w);
}
inline std::vector<int> challenge(const Seen& s,const Order& o,const Position& p,int first,
                                  Counts& seen,std::mt19937& gen){
    std::vector<int> actions;
    bool life=first>=R;
    bool close=o.prob.size()>1&&o.prob.front()-o.prob[1]<.2f;
    if(life){
        ++seen.revive;
    }else if(s.stock&Move){
        if(seen.early>=2)return actions;
        if(p.e.depth>1||(!resource(first)&&!close&&s.n<5&&p.e.depth))return actions;
        ++seen.early;
    }else if(s.stock&Mix){
        if(!resource(first)&&(seen.contacts>=3||p.e.depth>=2||(!close&&p.e.depth)))return actions;
        ++seen.contacts;
    }else{
        if(!resource(first)&&(seen.after>=3||(!close&&p.e.depth>=2)))return actions;
        ++seen.after;
    }
    auto add=[&](int a){
        if(a!=Fail&&p.eligible(a)&&std::find(actions.begin(),actions.end(),a)==actions.end())actions.push_back(a);
    };
    add(first);
    if(life){
        std::vector<int> cards;
        p.each([&](int k){if(k>=R&&k!=first)cards.push_back(k);});
        std::shuffle(cards.begin(),cards.end(),gen);
        if(!cards.empty()){
            auto value=[&](int a){State q=p.s;p.g.advance(q,a);return exits(p.g,q,3,256).all;};
            add(*std::max_element(cards.begin(),cards.end(),[&](int a,int b){return value(a)<value(b);}));
            add(cards.front());if(cards.size()>1)add(cards[1]);
        }
    }else{
        add(o.begin);add(M);add(U);add(S);
        for(int a:o.list)if(a!=first&&a!=o.begin){add(a);break;}
        for(int a:o.list)if(a>=0&&s.tiles[a].pile>0){add(a);break;}
        // Include a different non-clearing trial when there is an immediate
        // clear, without assuming that a new useful top is guaranteed.
        if(!resource(first)&&s.hit(first)&&close)
            for(int a:o.list)if(!s.hit(a)){add(a);break;}
    }
    if(actions.size()>6)actions.resize(6);
    return actions;
}

void play(const Mentor& model,int id,const Scene& d,std::ostream& file,Stats& log){
    std::mt19937 selection(0xe250418u+uint32_t(id)*0x4a6ff1u);
    std::mt19937 scenarios(0x981c401u+uint32_t(id)*0x185109u);
    World main(d,7|(selection()%2?8:0));
    Counts seen;
    Seen s;Mapping roots;
    int turn=0;
    while(main.left()){
        main.observe(s,roots);
        auto o=model.rank(s);
        int a=proposed(s,o);
        if(a==Fail)break;
        Position p;
        if(s.n>=3&&s.past>=45&&(resource(a)||s.n>=4||selection()%4==0)&&
           snapshot(s,p)&&p.eligible(a)){
            auto choices=challenge(s,o,p,a,seen,selection);
            if(choices.size()>1){
                Details detail(s,p,o);
                Row record;
                record.game=id;
                compress(record.context,detail.context);
                float features[6][Core];
                for(size_t i=0;i<choices.size();i++)detail.features(choices[i],Imagine,features[i]);
                compress(record.base,features[0]);
                ++log.sites;
                std::vector<int16_t> exact,checkAgain;
                s.encode(exact);
                for(int rep=0;rep<Replicas;rep++){
                    World w=main;
                    // Unwashed boards retain the original before any shuffle
                    // in half the scenarios, local permutations in three, and
                    // a global permutation in one. Already shuffled boards
                    // have exchangeable unseen faces under the simulator.
                    if((s.mixed&&rep>0)||rep>=4)randomize(w,scenarios(),!s.mixed&&rep<7);
                    Seen u;Mapping ids;w.observe(u,ids);u.encode(checkAgain);
                    check(checkAgain==exact&&u.last==s.last&&u.past==s.past,"public root changed");
                    for(int j=0;j<u.past;j++){
                        auto x=u.history[j],y=s.history[j];
                        check(x.x==y.x&&x.y==y.y&&x.z==y.z&&x.k==y.k,"history changed");
                    }
                    ++seen.groups;
                    uint32_t seed=scenarios();
                    record.site=turn*Replicas+rep;
                    record.root=follow(model,w,ids,a,seed,log);
                    for(int j=1;j<int(choices.size());j++){
                        compress(record.alternative,features[j]);
                        record.other=follow(model,w,ids,choices[j],seed,log);
                        check(record.root.gain+record.root.left==record.other.gain+record.other.left,"paired start");
                        log.saved+=record.root.left&&!record.other.left;
                        log.lost+=!record.root.left&&record.other.left;
                        ++log.arms;
                        file.write(reinterpret_cast<char*>(&record),sizeof record);
                    }
                }
            }
        }
        main.play(a,roots);
        check(++turn<=d.n+20,"long reference game");
    }
    main.audit();
    log.decisions+=turn;log.games++;log.win+=!main.left();
}
}
int main(int argc,char** argv){
    try{return expansion::run(argc,argv,expansion::play);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
