// The judge labels one observed pile per sampled observation. Selecting the
// observation, the pile, and computing its input all precede reading its label.
#include "trajectory.hpp"
#include "surface.hpp"
namespace expansion {
using draws::Context;
using draws::Colors;
struct Observation {
    int32_t game;
    int16_t turn,proposal,kinds,label,slot,stock;
    Context features;
};
static_assert(sizeof(Observation)==1296);

// A bright face not present in the observer's known set just before the tap.
// Unknown types share one outcome; no single new face has a separate outcome.
inline int label(const World& w,const Seen& s,int i){
    int found=0,result=s.kinds+1;
    for(int j:w.deck->below[i]){
        if(w.known[j]||w.gone[j])continue;
        bool bright=true;
        for(auto t:w.deck->above[j])if(t.upper!=i&&!w.gone[t.upper]){bright=false;break;}
        if(bright){
            ++found;
            result=w.name[int(w.color[j])];
            if(result<0)result=s.kinds;
        }
    }
    return found==1?result:s.kinds+1;
}

void compare(const World& w,const Seen& s,int i,int goal){
    World after=w;after.tap(i);
    int count=0,actual=-1;
    for(int j=0;j<w.deck->n;j++)if(after.lit[j]&&!w.known[j]){
        ++count;actual=w.name[int(w.color[j])];
    }
    check((count!=1?s.kinds+1:actual<0?s.kinds:actual)==goal,"draw target mismatch");
}

void run_game(const Mentor& model,int id,const Scene& scene,std::ostream& out,Stats& stats){
    std::mt19937 rng(2181093u+0x4bd1e217u*uint32_t(id));
    World w(scene,7|(rng()%2?8:0));
    Seen s;Mapping ids;int turn=0;
    while(w.left()){
        w.observe(s,ids);
        auto o=model.rank(s);int a=proposed(s,o);
        if(a==Fail)break;
        if(s.n<=5&&s.kinds+2<=Colors&&s.past>=8){
            bool preferred=Context::pile(s,a);
            int i=-1;
            if(preferred&&rng()%100<68)i=a;
            else if(rng()%100<(s.n>=3?30u:7u)){
                int count=0;
                for(int j=0;j<s.count;j++)if(Context::pile(s,j)&&rng()%(++count)==0)i=j;
            }
            if(i>=0){
                Observation row;
                row.game=id;row.turn=turn;row.proposal=i==a;
                row.kinds=s.kinds;row.slot=s.n;row.stock=s.stock;
                row.features.build(s,i);
                int physical=ids.ids[i];
                row.label=label(w,s,physical);
                if(id%64==0)compare(w,s,physical,row.label);
                ++stats.sites;stats.arms+=row.proposal;
                stats.saved+=row.label==s.kinds;stats.lost+=row.label>s.kinds;
                out.write((const char*)&row,sizeof row);
            }
        }
        w.play(a,ids);++turn;
        check(turn<scene.n+22,"game length");
    }
    w.audit();++stats.games;stats.decisions+=turn;stats.win+=!w.left();
}
}
int main(int argc,char** argv){
    try{return expansion::run(argc,argv,expansion::run_game);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
