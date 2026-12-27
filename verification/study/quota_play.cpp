// Blind play ends before tracing the order in which faces were revealed.
// No pre-generated order, future dimensions or deadlines go to the policy.
#include "quota.hpp"
#define STUDY_PATH_ONLY
#include "forensics.cpp"
namespace {
using quota::require;
std::string digest(const Level& l,int id,const Path& path,int bound){
  std::vector<quota::Tile> tiles;
  for(int i=0;i<l.b.n;++i){
    auto q=l.b.pos[i];tiles.push_back({q.x,q.y,q.z,l.type[i]});
  }
  std::vector<int> picks;
  for(auto a:path.moves)picks.push_back(a.pick);
  int length=int(picks.size()),n=l.b.n;
  quota::Geometry g(tiles);
  quota::Envelope e(g,picks,bound);
  auto s=fresh(l);
  int residues[MAXT]{},triples=0,seen=0,low=n*2,lowAt=0,freeAt=0;
  int light=0;
  for(int k=0;k<=length;++k){
    look(l,s);
    for(int i=0;i<n;++i){
      require((s.type[i]!=UNKNOWN)==(e.first[i]<=k));
      if(e.first[i]==k){
        ++seen;
        if(++residues[s.type[i]]==3){++triples;residues[s.type[i]]=0;}
      }
    }
    int extra=6+3*triples-k;
    require(extra>=0);
    if(extra<low){low=extra;lowAt=k;freeAt=seen-k;}
    if(k==length)break;
    int i=picks[k];
    require(!s.gone[i]&&l.b.visible(i,s.gone)==1.&&s.type[i]==l.type[i]);
    int t=s.type[i],m=int(s.bar.size());
    s.gone[i]=1;s.bar.push_back(0);
    s.last=insertBar(s.bar.data(),m,t)?-1:i;
    s.bar.resize(m);
    require(m<7);
  }
  for(int i=0;i<n;++i)light+=!s.gone[i]&&l.b.visible(i,s.gone)==1.;
  std::ostringstream out;
  out<<id<<','<<n<<','<<length<<','<<path.fingerprint<<','<<e.panels.size()<<','<<e.states
     <<','<<low<<','<<lowAt<<','<<freeAt<<','<<6+3*triples-length<<','<<seen-length<<','<<light;
  int previous=length+1;
  for(int mode:{0,1}){
    int left=-1,right=length+1;
    while(right>left+1){
      int mid=(right+left)/2;
      if(e.deficit(mid,mode).g)right=mid;
      else left=mid;
    }
    require(right<=previous);
    previous=right;
    require(!mode||right<=length||n==length);
    if(right<=length){
      require(length<n);
      auto miss=e.deficit(right,mode);
      require(miss.g&&miss.available<miss.g&&miss.need+right==3*miss.g+3);
      require(right==0||!e.deficit(right-1,mode).g);
      out<<','<<right<<','<<length-right<<','<<miss.need<<','<<miss.allowed<<','<<miss.g-miss.available;
    }else{
      require(!e.deficit(length,mode).g);
      out<<",-1,-1,-1,-1,-1";
    }
  }
  out<<'\n';
  return out.str();
}
}
int main(int argc,char** argv){
  if(argc!=6||fs::exists(argv[3]))return 1;
  auto p=std::make_unique<PolicyInput>();p->load();
  require(p->flow.chain==0);
  int jobs=std::stoi(argv[4]),bound=std::stoi(argv[5]);
  require(jobs>0&&jobs<=16&&bound>=4);
  std::ifstream ids(argv[2]);
  std::vector<int> tasks;int id;
  while(ids>>id)tasks.push_back(id);
  require(!tasks.empty()&&ids.eof());
  std::vector<std::string> result(tasks.size());
  share(jobs,int(tasks.size()),[&](int j){
    int i=tasks[j];
    std::ifstream src(fs::path(argv[1])/(std::to_string(i)+".txt"));
    Level l;Pos pos;int t;
    while(src>>pos.x>>pos.y>>pos.z>>t){l.b.pos.push_back(pos);l.type.push_back(t);}
    require(src.eof()&&!l.type.empty());
    l.b.build();
    auto line=play(l,*p);
    result[j]=digest(l,i,line,bound);
  });
  std::ofstream f(argv[3]);
  f<<"case,n,steps,path,panels,states,slack,slack_after,free_at,final_slack,final_known,bright,"
    "cut,lag,budget,supply,short,deps_cut,deps_lag,deps_budget,deps_supply,deps_short\n";
  for(const auto& line:result)f<<line;
  f.close();require(bool(f));
  std::cout<<tasks.size()<<" games checked\n";
}
