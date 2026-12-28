#include "trajectory.hpp"
namespace expansion {
// Stratification is solely by the information set and an independent sampling RNG.
inline bool sample(const Seen& s,const Order& o,int root,std::mt19937& gen){
    if(s.count>56||s.past<32||s.n<2||root==Fail)return false;
    if(resource(root))return true;
    if(s.n==6&&o.list.size()<2)return false;
    bool close=o.prob.size()>1&&std::abs(o.prob[0]-o.prob[1])<.18f;
    bool main=s.stock&Move;
    int rate=s.n==2?(close?5:2):s.n==6?15:s.n==3?6:10;
    if(s.n>=3&&s.n<6){
        if(!s.hit(root))rate+=s.n==5?20:8;
        if(close)rate+=5;
        if(!main)rate+=4;
    }
    return int(gen()%100)<rate;
}
inline std::vector<int> rivals(const Seen& s,const Order& o,const Position& p,int base,std::mt19937& gen){
    std::vector<int> result;
    auto add=[&](int a){
        if(base!=a&&a!=Fail&&p.eligible(a)&&std::find(result.begin(),result.end(),a)==result.end())
            result.push_back(a);
    };
    auto pick=[&](const std::vector<int>& v){
        if(!v.empty())add(v[gen()%v.size()]);
    };
    if(base>=R){
        std::vector<int> life;
        p.each([&](int a){if(a!=base&&a>=R)life.push_back(a);});
        if(life.empty())return result;
        std::shuffle(life.begin(),life.end(),gen);
        // Include one resource-aware and one unweighted alternative.
        auto strength=[&](int a){
            State q=p.s;p.g.advance(q,a);
            auto e=exits(p.g,q,3,160);
            return 50*e.depth+3*(e.all%8)+std::min(7,e.ways);
        };
        int best=-1;
        for(int a:life)best=std::max(best,strength(a));
        for(int a:life)if(strength(a)==best){add(a);break;}
        for(int a:life)if(a!=result.front()){add(a);break;}
        return result;
    }
    if(s.n==6&&resource(base)){
        add(M);add(S);add(U);
        return result;
    }
    std::vector<int> piles,early,delay;
    for(int a:o.list)if(a!=base){
        if(early.size()<4)early.push_back(a);
        if(a>=0&&s.tiles[a].pile>0)piles.push_back(a);
        if(!s.hit(a))delay.push_back(a);
    }
    bool protectedRoute=p.e.depth>=3,none=p.e.depth==0;
    if(s.n>=3){
        if(none||gen()%100<(protectedRoute?4u:20u))add(M);
        if((none&&(!(s.stock&Move)||gen()%3==0))||(!protectedRoute&&gen()%100<7u))add(S);
        if((none&&gen()%100<65)||(!protectedRoute&&gen()%100<9u))add(U);
    }
    if(resource(base))add(o.begin);
    if(!early.empty()&&gen()%100<72)add(early[0]);
    else if(!piles.empty()&&gen()%100<48)pick(piles);
    else if(gen()%100<27)pick(delay);
    else pick(early);
    if(none&&!piles.empty()&&gen()%100<54)pick(piles);
    if(!none&&s.hit(o.begin)&&s.n<=5&&!delay.empty()&&gen()%100<18)pick(delay);
    return result;
}
Span branch(const Mentor& model,const World& parent,const Mapping& ids,int a,Stats& total){
    World trial=parent;
    Timeline path;
    path.add(trial,a);trial.play(a,ids);
    Seen s;Mapping following;
    while(trial.left()){
        trial.observe(s,following);
        auto choice=model.rank(s);
        int next=proposed(s,choice);
        if(next==Fail)break;
        path.add(trial,next);trial.play(next,following);
    }
    trial.audit();total.decisions+=path.count;
    return path.label(0,trial);
}

void play(const Mentor& model,int id,const Scene& d,std::ostream& out,Stats& log){
    std::mt19937 gen(8190281u+uint32_t(id)*381832631u);
    int grant=7|((gen()%2)?8:0);
    World game(d,grant);
    Timeline path;
    std::vector<Row> rows;
    rows.reserve(64);
    Seen s;Mapping mapping;
    while(game.left()){
        game.observe(s,mapping);
        auto o=model.rank(s);
        int a=proposed(s,o);
        if(a==Fail)break;
        if(sample(s,o,a,gen)){
            Position p;
            if(snapshot(s,p)&&p.eligible(a)){
                auto compare=rivals(s,o,p,a,gen);
                if(!compare.empty()){
                    ++log.sites;
                    Details detail(s,p,o);
                    Row row;
                    row.game=id;row.site=path.count;
                    compress(row.context,detail.context);
                    float x[Core];
                    detail.features(a,Imagine,x);compress(row.base,x);
                    for(int challenger:compare){
                        detail.features(challenger,Imagine,x);
                        compress(row.alternative,x);
                        row.other=branch(model,game,mapping,challenger,log);
                        rows.push_back(row);++log.arms;
                    }
                }
            }
        }
        path.add(game,a);
        game.play(a,mapping);
    }
    game.audit();
    log.decisions+=path.count;log.games++;log.win+=!game.left();
    for(auto& r:rows){
        r.root=path.label(r.site,game);
        log.saved+=r.root.left&&!r.other.left;
        log.lost+=!r.root.left&&r.other.left;
        check(r.root.a!=r.other.a&&r.root.gain+r.root.left==r.other.gain+r.other.left,"label alignment");
    }
    out.write(reinterpret_cast<const char*>(rows.data()),sizeof(Row)*rows.size());
}

}
int main(int argc,char** argv){
    try{return expansion::run(argc,argv,expansion::play);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
