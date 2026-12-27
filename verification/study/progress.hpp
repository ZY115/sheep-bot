#pragma once
namespace heights {
struct Record {
  std::ofstream file;
  void open(const std::string& prefix){
    file.open(prefix+".prior.csv");
    if(!file)throw std::runtime_error("prior output");
    file<<"after,view,mode,warm,deep,usual,spread,towers,avg_tail,limit,raw,shown,lo,median,hi,draws\n"
        <<std::setprecision(12);
  }
  void measure(const View& v,Progress& display,const Plan& result,const Muse& m){
    double shown=display.update(v,result.left);
    display.total=std::nearbyint(display.total*10000.)/10000.;
    auto& r=roots::log->at[0];
    int edges=0,n=0;double diff=0;
    for(auto& t:m.crowd){
      if(std::abs(t.tail)>radius)throw std::runtime_error("support");
      edges+=std::abs(t.tail)==radius;
      diff+=t.tail;++n;
    }
    const char* mode=!m.stacks.empty()?"stacks":n?"tower":"other";
    if(std::abs(r.mean-result.left)>.0001)throw std::runtime_error("prior size mismatch");
    file<<v.past.size()<<','<<r.hash<<','<<mode<<','<<warm<<','<<m.site.deep<<','<<m.site.usual
        <<','<<m.site.spread<<','<<n<<','<<diff/std::max(1,n)<<','<<edges<<','<<result.left<<','
        <<shown<<','<<r.sizes[0]<<','<<r.sizes[1]<<','<<r.sizes[2]<<','<<r.nt<<'\n';
  }
  void close(){
    file.close();if(!file)throw std::runtime_error("prior write failed");
  }
};
inline thread_local Record* record=nullptr;
} // namespace heights
