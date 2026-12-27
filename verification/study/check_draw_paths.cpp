// Audit the first changed click. Both players finish their entire
// trajectory BEFORE attaching referee outcomes to a public observation.
#define STUDY_PATH_ONLY
#include "forensics.cpp"
namespace {
using lane::Frontier;
using lane::LastDraw;
using lane::Skyline;
struct At {
  int prefix=0,distinct=0;
  State s;
  int local[MAXT],global[MAXT]{};
  Level exposed;
  std::vector<int> ids;
  View v;
  At(const Level& l,const Path& a,const Path& b):s(fresh(l)){
    std::fill_n(local,MAXT,-1);exposed.b=l.b;
    while(prefix<int(std::min(a.moves.size(),b.moves.size()))){
      for(int i=0;i<l.b.n;++i)if(s.type[i]==UNKNOWN&&l.b.visible(i,s.gone)>=SEEN){
        int& k=local[l.type[i]];
        if(k<0){k=distinct;global[distinct++]=l.type[i];}
        s.type[i]=k;
      }
      int j=a.moves[prefix].pick;
      if(j!=b.moves[prefix].pick){
        exposed.type=s.type;
        v=screen(exposed,s,ids);
        return;
      }
      ++prefix;
      int n=int(s.bar.size());
      s.gone[j]=1;s.bar.push_back(0);
      s.last=insertBar(s.bar.data(),n,s.type[j])?-1:j;
      s.bar.resize(n);
    }
    throw std::logic_error("expected a changed move");
  }
  int tile(const Path& path)const{
    auto it=std::find(ids.begin(),ids.end(),path.moves[prefix].pick);
    if(it==ids.end())throw std::logic_error("unseen divergence");
    return int(it-ids.begin());
  }
  State truth(const Level& l)const{
    State g=s;
    for(auto& t:g.bar)t=global[t];
    for(int k=0;k<l.b.n;++k)if(g.type[k]>=0)g.type[k]=l.type[k];
    return g;
  }
};
void referee(const Level& l,const At& f,const Path& path,std::ostream& o){
  int p=f.prefix,i=path.moves[p].pick,t=l.type[i];
  auto s=f.truth(l);
  if(click(l,s,i))throw std::logic_error("no known clear expected");
  int changed=0,fresh=0,repeat=0,hit=0,held=0;
  for(int j=0;j<l.b.n;++j)if(!s.gone[j]&&s.type[j]<0&&l.b.visible(j,s.gone)>=SEEN){
    ++changed;
    if(l.b.visible(j,s.gone)==1.){
      ++fresh;repeat+=l.type[j]==t;
      int n=int(std::count(s.bar.begin(),s.bar.end(),l.type[j]));
      hit+=n==2;held+=n>0;
    }
  }
  look(l,s);
  Route r(l,s);int after=r.evidence();
  if(brute(l,s,2)!=(after<3))throw std::logic_error("full graph mismatch");
  int first=0,second=0,drawn=0,firstSlot=-1;
  for(int j=p+1;j<int(path.moves.size());++j){
    auto& d=path.moves[j];
    s.type[d.pick]=l.type[d.pick];
    drawn+=d.pile>0;
    if(click(l,s,d.pick)){
      if(!first){first=j-p+1;firstSlot=int(s.bar.size());}
      else{second=j-p+1;break;}
    }
  }
  if((first&&after==3)||(!first&&path.moves.size()==size_t(l.b.n)))throw std::logic_error("exit");
  o<<','<<changed<<','<<fresh<<','<<repeat<<','<<hit<<','<<held<<','<<after
   <<','<<first<<','<<firstSlot<<','<<second<<','<<drawn;
}
void header(std::ostream& o){
  o<<"case,n,after,slot,types,recognized,piles,pairs,loose,locked,shown,seen";
  for(const char* tag:{"old_","new_"}){
    for(const char* key:{"steps","path","rank","prob","mass","pile","bright","dim","held","seen"})
      o<<','<<tag<<key;
  }
  o<<",denominator";
  for(const char* tag:{"old_","new_"})for(const char* key:{"revealed","fresh","repeat","hit","match","after","first","slot","second","piles"})
    o<<','<<tag<<key;
  o<<'\n';
}
std::string inspect(const Level& l,const PolicyInput& base,int id,const Path& a,const Path& b){
  At f(l,a,b);
  const View& v=f.v;
  Skyline g;
  int kinds=std::max(15,f.distinct);
  if(!g.read(v,kinds))throw std::logic_error("observation");
  const auto& q=g.q;
  Frontier graph;
  if(!graph.prepare(v,g,1,1)||graph.solve(0,q.slot,1)>=8||graph.exhausted)
    throw std::logic_error("unavailable or known exit");
  std::vector<Candidate> order;
  if(!base.flow.rank(v,kinds,base,order)||order.front().tile!=f.tile(a))
    throw std::logic_error("different replay");
  LastDraw::Top top[LastDraw::MaxHeads];
  int n=0,rates[lane::K];std::fill_n(rates,lane::K,1);
  for(int i=0;i<g.n;++i)if(v.lit[i]&&v.pile[i]>0){
    if(n>=LastDraw::MaxHeads)throw std::logic_error("piles");
    top[n++]={i,v.type[i],std::min(3,v.pile[i])};
  }
  LastDraw draw(graph,kinds,n,top,rates);
  std::ostringstream out;
  out<<id<<','<<l.b.n<<','<<f.prefix<<','<<q.slot<<','<<kinds<<','<<f.distinct
     <<','<<n<<','<<q.pairs<<','<<q.loose<<','<<q.locked<<','<<g.n<<','<<g.m;
  LastDraw::Mass ref=-1;
  for(const Path* p:{&a,&b}){
    int i=f.tile(*p),t=v.type[i];
    auto it=std::find_if(order.begin(),order.end(),[&](Candidate c){return c.tile==i;});
    int j=0;while(j<n&&top[j].tile!=i)++j;
    if(j==n||it==order.end())throw std::logic_error("not a pile");
    auto mass=draw.score(j);
    if(mass<=ref)throw std::logic_error("non-increasing chance");
    ref=mass;
    out<<','<<p->moves.size()<<','<<p->fingerprint<<','<<(it-order.begin()+1)<<','<<it->prior
       <<','<<mass<<','<<v.pile[i]<<','<<q.free[t]<<','<<q.dim[t]<<','<<q.held[t]
       <<','<<q.took[t]+q.free[t]+q.dim[t];
  }
  if(ref!=draw.best(draw.start,7-q.slot))throw std::logic_error("best probability");
  out<<','<<draw.denominator();
  referee(l,f,a,out);referee(l,f,b,out);
  out<<'\n';
  return out.str();
}
}
int main(int argc,char** argv){
  if(argc!=5||fs::exists(argv[3]))return 2;
  auto current=std::make_unique<PolicyInput>();
  current->load();
  auto base=std::make_unique<PolicyInput>(*current);
  auto& d=base->flow.draw;
  if(d.mode!=1||d.flags||d.margin||d.from!=3||base->flow.chain)return 3;
  d.mode=0;
  std::vector<int> list;
  std::ifstream ids(argv[2]);int id;
  while(ids>>id)list.push_back(id);
  if(!ids.eof()||list.empty())return 4;
  std::vector<std::string> lines(list.size());
  share(std::stoi(argv[4]),int(list.size()),[&](int j){
    int i=list[j];
    std::ifstream src(fs::path(argv[1])/(std::to_string(i)+".txt"));
    Level l;Pos p;int t;
    while(src>>p.x>>p.y>>p.z>>t){l.b.pos.push_back(p);l.type.push_back(t);}
    if(!src.eof()||l.type.empty())throw std::logic_error("board");
    l.b.build();
    auto a=play(l,*base),b=play(l,*current);
    lines[j]=inspect(l,*base,i,a,b);
  });
  std::ofstream log(argv[3]);header(log);
  for(auto& s:lines)log<<s;
  log.close();
  std::cout<<lines.size()<<" paired trajectories\n";
  return log?0:5;
}
