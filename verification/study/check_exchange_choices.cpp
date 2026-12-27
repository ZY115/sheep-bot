// Replay accepted prefixes. The judge's interval selects which observations
// to log, but neither the interval nor the case number goes to either policy.
#define STUDY_PATH_ONLY
#include "forensics.cpp"
namespace {
void request(std::ostream& dest,const Level& l,int id,int after,int change,const std::vector<int>& played,
             const PolicyInput& base,const PolicyInput& swap){
  auto s=fresh(l);
  Level visible;visible.b=l.b;
  std::array<int,MAXT> name;name.fill(-1);
  int distinct=0,first=-1,last=-1,divergent=0;
  Budget b;b.blindMode=true;b.most=12;b.threads=1;
  if(after<0||after>=int(played.size())||(change!=-1&&change!=1))throw std::logic_error("interval");
  for(int k=0;k<=after;++k){
    for(int j=0;j<l.b.n;++j)if(s.type[j]==UNKNOWN&&l.b.visible(j,s.gone)>=SEEN){
      int& t=name[l.type[j]];if(t<0)t=distinct++;
      s.type[j]=t;
    }
    std::vector<int> ids;
    visible.type=s.type;
    auto v=screen(visible,s,ids);
    Plan orig,revised;
    auto act=[&](const PolicyInput& model,Plan& plan){
      if(!model.flow.choose(v,std::max(15,distinct),b,plan,model)||plan.line.size()!=1||
         plan.c.empty()||plan.line.front()!=plan.c.front().tile)throw std::logic_error("step");
      return ids.at(plan.line.front());
    };
    int a=act(base,orig),c=act(swap,revised);
    if(a!=c){
      if(s.type[a]!=s.type[c])throw std::logic_error("face mismatch");
      if(first<0)first=k;
      last=k;++divergent;
    }
    auto& chosen=change>0?orig:revised;
    int pick=played[k];
    if((change>0?a:c)!=pick||s.gone[pick])throw std::logic_error("path mismatch");
    if(k==after){
      if(first<0)throw std::logic_error("unchanged");
      int rank=0;
      for(auto p:chosen.c){
        auto j=p.tile;
        if(!v.lit[j])throw std::logic_error("dark target");
        int u=ids[j];
        int held=int(std::count(v.bar.begin(),v.bar.end(),v.type[j]));
        dest<<id<<','<<k<<','<<change<<','<<int(s.bar.size())<<','<<first<<','<<last<<','
            <<divergent<<','<<++rank<<','<<u<<','<<(u==a)<<','<<(u==c)<<','<<held<<','
            <<(s.type[u]==s.type[pick])<<','<<v.pile[j]<<','<<p.prior<<'\n';
      }
      return;
    }
    int n=int(s.bar.size());
    s.gone[pick]=1;s.bar.push_back(0);
    s.last=insertBar(s.bar.data(),n,s.type[pick])?-1:pick;
    s.bar.resize(n);
  }
}
}
int main(int argc,char**argv){
  if(argc!=5||fs::exists(argv[4]))return 1;
  auto swap=std::make_unique<PolicyInput>();swap->load();
  auto base=std::make_unique<PolicyInput>(*swap);
  if(!base->flow.precedence.gain||base->flow.chain||base->flow.protectOrder.period)return 3;
  base->flow.precedence.gain=0;
  int id,k,sign,n=0;
  std::ifstream indices(argv[3]);
  std::ofstream dest(argv[4]);
  dest<<"case,after,change,slot,first,last,choices,rank,raw,base,swap,in_bar,same,pile,prior\n";
  while(indices>>id>>k>>sign){
    std::ifstream f(fs::path(argv[1])/(std::to_string(id)+".txt"));
    Level l;Pos p;int t;
    while(f>>p.x>>p.y>>p.z>>t){l.b.pos.push_back(p);l.type.push_back(t);}
    if(!f.eof()||l.type.empty())return 4;
    l.b.build();
    std::ifstream tapfile(fs::path(argv[2])/(std::to_string(id)+".taps.csv"));
    std::string row;
    std::getline(tapfile,row);
    std::vector<int> played;
    while(std::getline(tapfile,row)){
      int c,a,x,y,z;
      std::replace(row.begin(),row.end(),',',' ');
      std::istringstream input(row);
      if(!(input>>c>>a>>x>>y>>z)||c!=id||x!=int(played.size())+1||z<0||z>=l.b.n)return 5;
      played.push_back(z);
    }
    request(dest,l,id,k,sign,played,*base,*swap);
    ++n;
  }
  dest.close();
  std::cout<<n<<" terminal prefixes replayed\n";
  return n>0&&indices.eof()&&dest?0:6;
}
