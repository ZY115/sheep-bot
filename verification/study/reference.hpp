// Judge-side only. Never send this object to a decision procedure. No card
// values or judge indices are read. A missing line at a live decision is fatal.
struct Reference {
  std::map<int,std::vector<int>> actions;
  bool enabled=false;
  explicit Reference(int id){
    const char* base=std::getenv("STUDY_FOLLOW");
    if(!base||!*base)return;
    enabled=true;
    std::ifstream in(std::string(base)+"/"+std::to_string(id)+".public.csv");
    int after,tile;
    while(in>>after>>tile)actions[after].push_back(tile);
    if(!in.eof()||actions.empty())throw std::runtime_error("bad public actions");
  }
  void apply(int after,std::vector<int>& line) const {
    if(enabled)line=actions.at(after);
  }
};
