// Produce teacher trajectories for CUDA imitation and paired policy improvement.
// No filtering by future outcome. Every decision can be replayed independently.
#include "trajectory.hpp"
#include "course_data.hpp"
namespace expansion {
using course::Frame;
using course::Deck;

inline int physical(const World& w,const Mapping& ids,int a){
    if(a==Fail||a==M||a==U||a==S)return a;
    if(a>=R)return R+w.physical(a-R,ids);
    return w.physical(a,ids);
}
inline Frame store(int id,const World& w,const Seen& s,const Order& o,const Mapping& ids,int a,int turn){
    Frame f{};
    f.id=id;f.turn=turn;
    f.n=w.n;f.stock=w.stock;f.mixed=w.mixed;f.last=w.last;f.held=w.held;f.past=w.past;f.kinds=s.kinds;
    f.best=short(physical(w,ids,a));f.base=short(physical(w,ids,o.begin));
    for(int i=0;i<6;i++){
        f.tray[i]=i<f.n?w.tray[i]:-1;
        f.rack[i]=w.stack[i/2]>i%2?w.shelf[i/2][i%2]:-1;
    }
    for(int k=0;k<4;k++){
        f.rank[k]=k<int(o.list.size())?short(physical(w,ids,o.list[k])):-999;
        f.prob[k]=k<int(o.prob.size())?short(std::clamp(o.prob[k],0.f,1.f)*30000.f+.5f):0;
    }
    for(int i=0;i<w.deck->n;i++){
        if(w.gone[i])course::set(f.gone,i);
        if(!w.gone[i]&&w.known[i])course::set(f.known,i);
        if(w.lit[i])course::set(f.lit,i);
    }
    for(int k=0;k<24;k++)f.cleared[k]=w.paid[k];
    return f;
}

void play(const Mentor& teacher,int id,const Scene& d,std::ostream& file,Stats& stats){
    check(d.n<=course::N,"scene limit");
    std::mt19937 gen(2800231u+9192723u*unsigned(id));
    int grant=(gen()%2==0)?7:15;
    World w(d,grant);
    Deck deck{};
    deck.id=id;deck.total=d.n;
    for(int i=0;i<d.n;i++){
        auto q=d.card[i];
        check(q.x>=0&&q.x<=79&&q.y>=0&&q.y<=90&&q.z>=0&&q.z<256&&q.pile>=-1&&q.pile<=14,"card encoding");
        deck.cell[i]=q.x|(q.y<<7)|(q.z<<14)|((q.pile+1)<<22)|(q.k<<26);
    }
    std::vector<Frame> frames;frames.reserve(d.n+20);
    Seen s;Mapping roots;
    while(w.left()){
        w.observe(s,roots);
        Order o=teacher.rank(s);
        int a=proposed(s,o);
        if(a==U&&(w.stock&4)&&!(w.stock&1)&&w.n==6)a=S;
        if(a==Fail)break;
        Frame f=store(id,w,s,o,roots,a,int(frames.size()));
        frames.push_back(f);
        stats.arms+=a==M||a==U||a==S||a>=R;
        stats.saved+=a==S;stats.lost+=a==U;
        w.play(a,roots);
        check(int(frames.size())<d.n+22,"long game");
    }
    w.audit();++stats.games;stats.win+=!w.left();
    deck.steps=int(frames.size());deck.left=w.left();
    stats.sites+=frames.size();stats.decisions+=frames.size();
    for(int i=0;i<d.n;i++)deck.after[i]=course::Byte(w.color[i]);
    file.write((const char*)&deck,sizeof(Deck));
    file.write((const char*)frames.data(),frames.size()*sizeof(Frame));
}
}
int main(int argc,char** argv){
    try{return expansion::run(argc,argv,expansion::play);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
