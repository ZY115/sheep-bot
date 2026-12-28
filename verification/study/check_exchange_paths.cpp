// Offline audit. Finish both blind trajectories before constructing the
// transitive closure on the true board. No per-card labels are exported.
#include "certificate.hpp"
#define STUDY_PATH_ONLY
#include "forensics.cpp"
namespace {
struct Verifier {
  static std::vector<certificate::Tile> raw(const Level& level){
    std::vector<certificate::Tile> out;
    for(int i=0;i<level.b.n;++i){
      auto p=level.b.pos[i];out.push_back({p.x,p.y,p.z,level.type[i]});
    }
    return out;
  }
  certificate::Judge j;
  explicit Verifier(const Level& level):j(raw(level),8){}
  bool check(const Path& path,int x=-1,int y=-1)const{
    auto s=j.start;
    for(auto e:path.moves){
      int i=e.pick==x?y:e.pick==y?x:e.pick;
      int u=j.order[i];
      if(!j.lit(s,u)||!j.safe(s,u))return false;
      s=j.step(s,u);
    }
    return s.n>0||s.tray==0;
  }
  certificate::Set down(int raw)const{
    certificate::Set result;
    for(int k=0;k<j.n;++k)if(k!=j.order[raw]&&j.deps[k].has(j.order[raw]))result.add(k);
    return result;
  }

  std::string query(int id,const Path& a,const Path& b)const{
    using certificate::require;
    require(check(a)&&check(b));
    int n=int(std::min(a.moves.size(),b.moves.size())),k=0;
    while(k<n&&a.moves[k].pick==b.moves[k].pick)++k;
    require(k<n);
    int x=a.moves[k].pick,y=b.moves[k].pick;
    require(j.kind[j.order[x]]==j.kind[j.order[y]]);
    auto u=down(x),v=down(y);
    bool forward=(u&v)==u,reverse=(u&v)==v;
    bool saved=a.moves.size()==size_t(j.n),won=b.moves.size()==size_t(j.n);
    bool old_to_new=saved&&check(a,x,y),new_to_old=won&&check(b,x,y);
    require(!(saved&&forward)||old_to_new);
    require(!(won&&reverse)||new_to_old);
    certificate::Set ha,hb;
    int reunion=0;
    for(int i=k;i<n;++i){
      ha.add(a.moves[i].pick);hb.add(b.moves[i].pick);
      if(ha==hb){reunion=i-k+1;break;}
    }
    std::ostringstream line;
    line<<id<<','<<k<<','<<a.moves[k].slot<<','<<a.moves.size()<<','<<a.fingerprint<<','
        <<b.moves.size()<<','<<b.fingerprint<<','<<u.count()<<','<<v.count()<<','<<(u&v).count()
        <<','<<int(forward)<<','<<int(reverse)<<','<<int(old_to_new)<<','<<int(new_to_old)<<','<<reunion<<'\n';
    return line.str();
  }
};
}
int main(int argc,char** argv){
  if((argc!=5&&argc!=6)||fs::exists(argv[3]))return 2;
  if(argc==6&&!fs::create_directory(argv[5]))return 6;
  auto current=std::make_unique<PolicyInput>();current->load();
  auto base=std::make_unique<PolicyInput>(*current);
  if(!base->flow.precedence.gain||base->flow.chain||base->flow.protectOrder.period)return 3;
  base->flow.precedence.gain=0;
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
    Verifier check(l);
    lines[j]=check.query(i,a,b);
    if(argc==6){
      std::ofstream traj(fs::path(argv[5])/(std::to_string(i)+".local"));
      for(auto* game:{&a,&b}){
        for(const auto& step:game->moves)traj<<step.pick<<' ';
        traj<<'\n';
      }
      traj.close();certificate::require(bool(traj));
    }
  });
  std::ofstream log(argv[3]);
  log<<"case,after,slot,old_steps,old_path,new_steps,new_path,old_under,new_under,common,"
       "forward,reverse,old_to_new,new_to_old,reunion\n";
  for(auto& row:lines)log<<row;
  log.close();
  std::cout<<lines.size()<<" paired trajectories checked\n";
  return log?0:5;
}
