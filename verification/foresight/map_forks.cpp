// Reconstruct the original synthetic observation during a checked physical
// replay. No branch result or next state is provided to Expand::features.
#include "trajectory.hpp"
#include "course_data.hpp"
#include "branch_features.hpp"
namespace expansion {
using descriptions::Expand;
struct Request {int game,turn,arm,physical;};
struct Encoded {
    int game,turn,index,physical,code,ok;
    _Float16 x[descriptions::Wide];
};
static_assert(sizeof(Encoded)==24+2*descriptions::Wide);
static fs::path walks;
static Supplement posterior;
static std::vector<std::vector<Request>> requests;
static int offset=0;
static int paths=16;

inline int code(const World& w,const Seen& s,const Mapping& map,int physical){
    if(physical<0)return physical;
    int i=physical>=R?physical-R:physical;
    for(int j=0;j<s.count;j++)if(map.ids[j]==i&&s.tiles[j].lit)return (physical>=R?R:0)+j;
    for(int j=0;j<3;j++)if(w.stack[j]==1&&w.shelf[j][0]==i){
        check(physical<R,"revival from reserve");
        return -1-w.name[int(w.color[i])];
    }
    throw std::logic_error("no mapping");
}
inline void exact(const World& w,const Seen& s,const course::Frame& f){
    check(s.past==f.past&&s.n==f.n&&s.stock==f.stock&&s.kinds==f.kinds&&
          f.held==w.held&&f.last==w.last&&f.mixed==int(w.mixed),"trace disagreement");
    for(int k=0;k<w.n;k++)check(f.tray[k]==w.tray[k],"tray order");
    for(int k=0;k<6;k++)
        check(f.rack[k]==(w.stack[k/2]>k%2?w.shelf[k/2][k%2]:-1),"spare order");
    for(int j=0;j<w.deck->n;j++){
        check(w.gone[j]==course::has(f.gone,j)&&w.lit[j]==course::has(f.lit,j)&&
              (w.known[j]&&!w.gone[j])==course::has(f.known,j),"visibility changed");
    }
}
void play(const Mentor& teacher,int id,const Scene& d,std::ostream& file,Stats& stats){
    static thread_local std::ifstream in;
    if(id%16==0){
        in=std::ifstream(walks/(std::to_string(id)+".bin"),std::ios::binary);
        check(bool(in),"missing trajectory");
    }
    course::Deck deck;
    in.read((char*)&deck,sizeof deck);
    check(bool(in)&&deck.total==d.n&&deck.id==id,"deck mismatch");
    std::vector<course::Frame> frames(deck.steps);
    in.read((char*)frames.data(),sizeof(course::Frame)*frames.size());
    check(bool(in)&&frames.size()>0,"frame mismatch");
    World w(d,frames[0].stock);
    Seen s;Mapping ids;
    auto& v=requests.at(id-offset);
    size_t cursor=0;
    for(auto& f:frames){
        w.observe(s,ids);
        if(cursor<v.size()&&v[cursor].turn==f.turn){
            check(v[cursor].arm==0&&f.best==v[cursor].physical,"incumbent");
            exact(w,s,f);
            std::vector<int16_t> packet;s.encode(packet);
            Position p;
            bool valid=s.count<=56&&p.load(packet.data(),int(packet.size()));
            Order o;
            std::unique_ptr<Expand> ex;
            if(valid){
                o=teacher.rank(s);
                int best=proposed(s,o);
                if(best==U&&(w.stock&4)&&!(w.stock&1)&&w.n==6)best=S;
                check(best==code(w,s,ids,f.best),"teacher alignment");
                ex=std::make_unique<Expand>(s,p,o,posterior,packet.data());
                ++stats.sites;
            }
            int j=0;
            while(cursor<v.size()&&v[cursor].turn==f.turn){
                auto a=v[cursor++];
                check(a.game==id&&a.arm==j++,"ordering");
                int k=code(w,s,ids,a.physical);
                Encoded e{a.game,a.turn,a.arm,a.physical,k,int(valid),{}};
                if(valid){
                    check(p.eligible(k),"illegal query");
                    float x[descriptions::Wide];ex->features(k,Imagine,paths,x);
                    compress(e.x,x);
                    ++stats.arms;
                }
                file.write((char*)&e,sizeof e);
            }
        }
        int k=code(w,s,ids,f.best);
        w.play(k,ids);
    }
    check(cursor==v.size()&&w.left()==deck.left,"final trace disagreement");
    for(int j=0;j<w.deck->n;j++)check(w.color[j]==deck.after[j],"shuffle changed");
    w.audit();++stats.games;stats.decisions+=deck.steps;
}
int encode(int argc,char** argv){
    check(argc==11,"map arguments");
    walks=argv[7];
    paths=std::stoi(argv[10]);
    check(paths>=0&&paths<=128,"rollout budget");
    std::ifstream input(argv[8],std::ios::binary);
    int per=std::stoi(argv[5]);
    offset=std::stoi(argv[3])*per;
    requests.resize(std::stoi(argv[4])*per-offset);
    Request a;
    while(input.read((char*)&a,sizeof a))requests.at(a.game-offset).push_back(a);
    check(input.eof()&&!input.gcount(),"bad candidates");
    std::ifstream net(argv[9],std::ios::binary);
    std::vector<float> z(sizeof(posterior)/4);
    check(bool(net.read((char*)z.data(),sizeof(posterior))),"face model");
    posterior.load(z.data(),int(z.size()));
    return run(7,argv,play);
}
}
int main(int argc,char** argv){
    try{return expansion::encode(argc,argv);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
