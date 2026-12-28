// Reuse race.cpp's judge, with independent case selection and trace files.
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
namespace fs=std::filesystem;
static int option(const char* name,int fallback) {
  return std::getenv(name)?std::stoi(std::getenv(name)):fallback;
}
static Level loadCase(const fs::path& file){
  Level l; std::ifstream in(file);
  int t;Pos p;
  while(in>>p.x>>p.y>>p.z>>t){
    if(t<0||t>=MAXT)throw std::runtime_error("invalid type");
    l.type.push_back(t);l.b.pos.push_back(p);
  }
  if(!in.eof() || l.type.empty() || l.type.size()>MAXN || l.type.size()%3)
    throw std::runtime_error("invalid case: "+file.string());
  return l;
}
static int run(int argc,char** argv){
  if(argc!=4)throw std::runtime_error("study.exe <boards dir> <ids file> <new output dir>");
  const fs::path base=argv[1],out=argv[3];
  const int jobs=option("JOBS",16), details=option("DETAILS",0), profile=option("PROFILE",0);
  Budget b;b.threads=1;b.rollouts=option("SIMS",240);b.hard=option("HARD",10);
  b.millis=option("MILLIS",0);b.most=option("MOST",12);
  study::guardLevel=option("GUARD",4);study::latePercent=option("LATE",0);
  if(jobs<1 || jobs>32 || b.rollouts<1 || b.millis<0 || b.hard<1 || b.most<1)
    throw std::runtime_error("invalid budget");
  std::vector<int> ids;std::vector<Level> input;std::set<int> seen;
  std::ifstream list(argv[2]);int id;
  while(list>>id){
    if(!seen.insert(id).second || id<0)throw std::runtime_error("invalid id");
    ids.push_back(id);input.push_back(loadCase(base/(std::to_string(id)+".txt")));
  }
  if(!list.eof() || ids.empty())throw std::runtime_error("invalid list");
  auto models=std::make_unique<Models>();
  if(!models->load("solver/net.bin"))throw std::runtime_error("model load failed");
  if(const char* file=std::getenv("STUDY_NET"); file && *file && !models->blind.load(file))
    throw std::runtime_error("alternate blind model failed");
  if(!fs::create_directories(out))throw std::runtime_error("use a new directory");
  std::ofstream csv(out/"games.csv"),events(out/"events.csv"),log(out/"run.txt");
  csv<<"case,n,win,steps,looks,blocked,invalid,path,visits_incl_review,ms,mae,neat,real,seen,blind,review,change,guard,infer,graph,sample,tree,model,guard_ms,p50_decision,p95_decision\n";
  events<<"case,after,next_clear\n";
  log<<__VERSION__<<" jobs="<<jobs<<" sims="<<b.rollouts<<" hard="<<b.hard
     <<" most="<<b.most<<" millis="<<b.millis<<" guard="<<study::guardLevel
     <<" late="<<study::latePercent<<" details="<<details<<" profile="<<profile<<std::endl;
  std::mutex lock;int done=0,wins=0,invalid=0;
  auto start=Clock::now();
  share(jobs,int(ids.size()),[&](int k){
    study::Record r;
    r.details=details;r.profile=profile;study::record=&r;
    const int i=ids[k];
    if(details){
      r.trace.open(out/(std::to_string(i)+".csv"));
      r.trace<<"after,review_call,seed,view,bar,tiles,layout,draw,candidates,proposed,guard,guarded,action,reviews,changes\n"<<std::setprecision(12);
    }
    Score a=one(std::move(input[k]),i,models.get(),b);
    study::record=nullptr;
    if(details){r.trace.close();if(!r.trace)throw std::runtime_error("trace write failed");}
    if(!a.looks||a.steps>a.n||a.won!=(a.steps==a.n))throw std::runtime_error("invalid result");
    auto& d=r.decisions;std::sort(d.begin(),d.end());
    std::string line=a.line(i);line.pop_back();
    std::lock_guard<std::mutex> hold(lock);
    csv<<line<<','<<r.interventions;
    for(double x:r.ms)csv<<','<<x;
    csv<<','<<d[d.size()/2]<<','<<d[d.size()*95/100]<<std::endl;
    for(size_t j=0;j<r.changes.size();++j)events<<i<<','<<r.changes[j]<<','<<r.next[j]<<'\n';
    ++done;wins+=a.won;invalid+=a.bad;
    if(done%160==0)std::cout<<done<<"/"<<ids.size()<<std::endl;
  });
  csv.close();events.close();
  if(!csv||!events||done!=int(ids.size()))throw std::runtime_error("incomplete results");
  std::ostringstream msg;msg<<wins<<"/"<<done<<" invalid="<<invalid<<" seconds="<<study::elapsed(start)/1000.;
  std::cout<<msg.str()<<std::endl;log<<msg.str()<<std::endl;
  return invalid?1:0;
}
int main(int argc,char** argv){
  try{return run(argc,argv);}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
}
