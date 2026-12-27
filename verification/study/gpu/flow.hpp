// Pure CPU policy for a public View. This module has no access to the
// simulator, case id, sampled hidden cards, or the training environment.
#pragma once
#include "skyline.hpp"
#include "frontier.hpp"
#include "space.hpp"
#include "clearance.hpp"
#include "peek.hpp"
#include "relief.hpp"
#include "cushion.hpp"
#include "cascade.hpp"
#include "rates.hpp"
#include "mixer.hpp"
#include "pivot_net.hpp"
#include "review.hpp"
#include "tight.hpp"
#include "trail.hpp"
#include "lastdraw.hpp"
#include "double_draw.hpp"
#include "reserve.hpp"
#include "defer.hpp"
#include "continuity.hpp"
#include "substitute.hpp"
#include "precedence.hpp"
#include "bottlenecks.hpp"
#include "exposure_net.hpp"
#include "lens.hpp"
#include "risk_net.hpp"
#include "switch_model.hpp"
#include "contrast.hpp"
#include "rescue.hpp"
#include "messages.hpp"
#include "timing.hpp"
#include "pause.hpp"
#include "batch.hpp"
#include "cover_odds.hpp"
#include "stage.hpp"
#include "height.hpp"
#include <stdexcept>
#include <numeric>
namespace lane {
struct Flow {
  Player other{},third{};
  std::shared_ptr<Player> later;
  std::shared_ptr<Router> router;
  Pivot pivot;
  bool pair=false,trio=false,correctAll=false;
  int merger=0;   // 0: log odds, 1: probability mixture, 2: clipped log odds
  int veto=0,begin=4;
  int chain=0,span=1,margin=0,stop=6,batchCap=0;
  bool partial=true;
  int lens=0;
  int orientation=0;
  int pace=0,only=0;
  double influence=0.;
  int ordering=0,burst=0,sense=0;
  int horizon=0,kind=0,pressure=3,effort=256;
  int capacityMode=0;
  float sparePrice=0.f;
  double bonus=1.;
  std::shared_ptr<RiskNet> risk;
  Intervention alternative;
  Comparison comparison;
  ClearPolicy settle;
  PeekPolicy peek;
  AidPolicy aid;
  Cushion cushion;
  SecondLook cascade;
  Rates rates;
  Review review;
  TightRule tight;
  DrawPolicy draw;
  DoublePolicy future;
  Reserve reserve;
  Defer defer;
  KeepRoom keep;
  Substitute substitute;
  Precedence precedence;
  OptionsPolicy routes;
  Protect protectOrder;
  ExposurePolicy exposure;
  Pause pause;
  BatchPlanner batch;
  HiddenOrder uncertainty;
  Stage stage;
  anticipate::Adviser advice;
  std::shared_ptr<Messages> messages;
  float strength=1.f;
  int riskMode=2;
  double riskGain=0.;
  double ratio=1.,weight=1.;
  void configure(){
    auto specified=[](const char* name){auto p=std::getenv(name);return p&&*p?p:nullptr;};
    auto option=[&](const char* name,int base){auto p=specified(name);return p?std::stoi(p):base;};
    if(auto path=specified("STUDY_OTHER")){
      if(!other.load(path))throw std::runtime_error("invalid second model");
      pair=true;
    }
    if(auto path=specified("STUDY_THIRD")){
      if(!pair||!third.load(path))throw std::runtime_error("invalid third model");
      trio=true;
    }
    merger=option("STUDY_MERGE",0);ratio=option("STUDY_RATIO",100)*.01;
    correctAll=option("STUDY_CORRECT_ALL",0)!=0;
    if(auto path=specified("STUDY_ROUTER")){
      router=std::make_shared<Router>();
      if(!pair||!correctAll||trio||merger||ratio!=.5||other.tactical||
         !other.publicInputs||other.context||!router->load(path))
        throw std::runtime_error("invalid routing pair");
    }
    weight=option("STUDY_THIRD_WEIGHT",100)*.01;
    veto=option("STUDY_VETO",0);begin=option("STUDY_BEGIN",4);
    chain=option("STUDY_CHAIN",0);span=option("STUDY_SPAN",4);
    batchCap=option("STUDY_BATCH_CAP",0);
    if(batchCap<0||batchCap>7||(batchCap&&chain!=3))
      throw std::runtime_error("invalid guarded batch");
    const bool unguarded=chain&&!batchCap;
    partial=option("STUDY_PARTIAL",1)!=0;
    lens=option("STUDY_LENS",0);
    orientation=option("STUDY_ORIENTATION",0);
    if(orientation<0||orientation>3||(orientation&&chain))throw std::runtime_error("invalid orientation");
    if(lens<0||lens>3)throw std::runtime_error("invalid observation filter");
    pace=option("STUDY_PACE",0);only=option("STUDY_CONTINUE",0);
    influence=option("STUDY_FORCE",0)*.01;
    if(pace<0||pace>6||only<0||only>2||influence<0||influence>80)throw std::runtime_error("bad pace settings");
    ordering=option("STUDY_ORDER",0);
    burst=option("STUDY_BURST",0);sense=option("STUDY_SENSE",0);
    if(burst<0||burst>3||sense<0||sense>5)throw std::runtime_error("invalid plan controls");
    horizon=option("STUDY_FRONT",0);kind=option("STUDY_RULE",1);
    pressure=option("STUDY_PRESSURE",3);effort=option("STUDY_WORK",256);
    bonus=.01*option("STUDY_BONUS",100);
    capacityMode=option("STUDY_CAPACITY",0);
    sparePrice=.01f*option("STUDY_SPARE",0);
    if(capacityMode<0||capacityMode>5||sparePrice<0||sparePrice>100)
      throw std::runtime_error("invalid capacity preference");
    if(horizon<0||horizon>6||kind<1||kind>5||pressure<0||pressure>6||effort<1||
       effort>100000||bonus<0||bonus>100)throw std::runtime_error("invalid frontier");
    if(auto path=specified("STUDY_RISK")){
      risk=std::make_shared<RiskNet>();
      riskMode=option("STUDY_CRITERION",2);riskGain=.01*option("STUDY_PREFERENCE",1500);
      if(pair||!risk->load(path)||riskGain<0||riskGain>500||riskMode<1||riskMode>8||horizon!=3||kind!=1)
        throw std::runtime_error("invalid secondary ranking");
    }
    if(ordering<0||ordering>4)throw std::runtime_error("invalid action ordering");
    if(auto path=specified("STUDY_LINKS")){
      strength=.01f*option("STUDY_ATTENTION",100);
      messages=std::make_shared<Messages>();
      if(!messages->load(path)||strength<0||strength>5||pair)
        throw std::runtime_error("invalid edge model");
    }
    advice.load(option,specified);
    alternative.load(option,specified);
    settle.configure(option);
    peek.configure(option);
    aid.configure(option);
    cushion.configure(option);
    cascade.configure(option);
    rates.load(option,specified);
    if(rates.reader&&(!cascade.rule||cascade.prior))throw std::runtime_error("invalid spatial probe");
    review.configure(option);
    tight.configure(option);
    draw.configure(option);
    future.configure(option);
    if(future.depth&&(draw.mode||chain||risk||alternative.model||review.projected()||pace||veto))
      throw std::invalid_argument("future draws require one new observation per tap");
    reserve.configure(option);
    keep.configure(option);
    if(keep.depth&&!reserve.horizon)throw std::logic_error("room curve without a reservation");
    substitute.configure(option);
    precedence.configure(option);
    routes.configure(option);
    if(precedence.gain&&(unguarded||review.rule||orientation||lens||ordering))
      throw std::invalid_argument("exchange preference needs an unfiltered decision");
    if(substitute.depth&&(unguarded||review.rule||orientation||lens||ordering))
      throw std::invalid_argument("substitution needs fresh observations");
    if(reserve.horizon&&unguarded)throw std::logic_error("reserve requires one-tap or guarded play");
    if(draw.mode&&(unguarded||risk||alternative.model||review.projected()||pace||veto))
      throw std::invalid_argument("draw policy requires single or guarded public actions");
    if(batchCap&&(ordering||pace||veto||review.rule||horizon||lens||orientation))
      throw std::invalid_argument("a guarded batch must preserve public input and action order");
    protectOrder.configure(option);
    defer.configure(option);
    if(defer.flags&&(!protectOrder.complete||unguarded||review.rule||lens||ordering))
      throw std::logic_error("deferred match needs a guarded fresh observation");
    pivot.configure(option,specified);
    if(pivot.model&&(!pair||!correctAll||trio||merger||ratio!=.5||router||!other.publicInputs||
                     other.tactical||other.context||review.rule||chain||tight.criterion||horizon||
                     lens||advice.reader||veto||pace||settle.rule||capacityMode))
      throw std::runtime_error("invalid disagreement pair");
    if((protectOrder.period&&((!tight.criterion&&!review.projected())||protectOrder.period<2))||
       ((protectOrder.flags||protectOrder.complete)&&(unguarded||review.rule))||
       (protectOrder.period&&!protectOrder.flags&&!protectOrder.complete&&review.rule<13))
      throw std::runtime_error("invalid continuation option");
    if((review.rule==13&&!tight.criterion)||(tight.criterion&&(unguarded||(review.rule&&review.rule!=13))))
      throw std::runtime_error("saturated tray rule requires a single or guarded public action");
    exposure.load(option,specified);
    if(exposure.net&&(pair||risk||advice.reader||messages||veto||pace||alternative.model||chain||review.rule))
      throw std::runtime_error("exposure expects an unfiltered one-tap policy");
    if(review.rule&&(chain||lens||advice.reader||messages||risk))
      throw std::runtime_error("review expects an unfiltered one-step controller");
    if(cascade.rule&&(pair||risk||messages||advice.reader||veto||pace||alternative.model||horizon||peek.rule))
      throw std::runtime_error("two reveals require a single public actor without a one-reveal bonus");
    if(cushion.flags&&(pair||risk||messages||advice.reader||veto||pace||alternative.model||horizon||chain))
      throw std::runtime_error("cushion requires a one-tap public controller");
    if(aid.rule&&(pair||risk||messages||advice.reader||veto||pace||alternative.model||horizon))
      throw std::runtime_error("relief expects a single capacity-based actor");
    if(peek.rule&&(pair||risk||messages||advice.reader||veto||pace||alternative.model||horizon))
      throw std::runtime_error("peek expects the capacity-based public policy");
    comparison.load(option,specified);
    if(comparison.model&&(pair||risk||messages||advice.reader||veto||pace||alternative.model||aid.rule||cushion.flags||cascade.rule||
        (comparison.mode==2&&(!settle.rule||horizon))||(comparison.mode==1&&settle.rule)))
      throw std::runtime_error("comparison requires one unmodified actor or a tray adjustment");
    pause.load(option,specified);
    batch.load(option,specified);
    if(batch.net&&(chain!=3||span>6||span<2||pause.net||ordering||advice.reader))
      throw std::invalid_argument("batch planner expects ordered, guarded proposals of up to six taps");
    uncertainty.configure(option);stage.configure(option);
    if(stage.mode&&(!trio||!correctAll||merger||router||messages||!third.capacity))
      throw std::invalid_argument("public gate expects two corrected capacity actors");
    if(auto path=specified("STUDY_LATER")){
      later=std::make_shared<Player>();
      if(!stage.mode||!later->load(path)||!other.publicInputs||!later->publicInputs||
         later->tactical||other.tactical||later->context||other.context)
        throw std::invalid_argument("stage partner requires two plain public secondary actors");
    }
    if(uncertainty.depth&&(review.rule||ordering||advice.reader||orientation||pace||risk||
                          (chain&&!batchCap)))
      throw std::invalid_argument("hidden order protection needs single or guarded taps");
    if(pause.net&&(!chain||ordering||advice.reader))
      throw std::runtime_error("the re-observation test requires an ordered public plan");
    if(alternative.model&&(pair||risk||advice.reader||messages||veto||pace||horizon!=3||kind!=1))
      throw std::runtime_error("switches require the plain public three-clear actor");
    if(advice.reader&&advice.turn&&chain)throw std::runtime_error("online forecasts require one step at a time");
    margin=option("STUDY_MARGIN",0);stop=option("STUDY_STOP",6);
    if(merger<0||merger>2||ratio<=0||weight<=0||begin<0||begin>6||veto<0||veto>3||
       chain<0||chain>5||span<1||span>12||margin<0||margin>100||stop<1||stop>6)
      throw std::runtime_error("invalid flow configuration");
  }

  // A certificate that after selecting i some triple can still be taken
  // from the CURRENTLY bright set. It need not be the very next move.
  static bool exit(const Stats& q,int t){
    if(q.held[t]==2)return true;
    const int space=CAP-q.slot-1;
    for(int u=0;u<q.types;++u){
      const int need=3-q.held[u]-(u==t);
      if(need<=space&&q.free[u]-(u==t)>=need)return true;
    }
    return false;
  }
  static std::vector<float> score(const Player& model,const std::vector<Moments>& rows,
                                  const Messages* attention=nullptr,const Links* labels=nullptr,float amount=1.f){
    int n=int(rows.size());
    std::vector<float> result(n),local(model.context||attention?64*n:0);
    float pool[128]={};
    for(int i=0;i<n;++i){
      const auto* x=rows[i].sum;const auto* z=model.publicInputs?x+Whole:nullptr;
      result[i]=(model.context||attention)?model.evaluate(x,pool,local.data()+64*i,z,rows[i].proof,rows[i].neighbors):
                              model.evaluate(x,nullptr,nullptr,z,rows[i].proof,rows[i].neighbors);
    }
    model.rescore(pool,local.data(),result.data(),n);
    if(attention){
      if(!model.tactical||!labels)throw std::runtime_error("missing attention inputs");
      attention->adjust(local.data(),*labels,result,amount);
    }
    return result;
  }
  static void scale(std::vector<float>& logits,double temp,int merge){
    const float top=*std::max_element(logits.begin(),logits.end());
    double total=0;
    for(auto& f:logits){
      f=float((f-top)/temp);
      if(merge==2)f=std::max(-4.f,f);
      if(merge==1)total+=(f=std::exp(f));
    }
    if(merge==1)for(auto& f:logits)f=float(f/total);
  }

  // Prefer longer known continuations. Do not interpret running out
  // of nodes as a loss. Skip the entire adjustment if any result is
  // indeterminate. Normative scores express an ordering, not win odds.
  void protect(const View& v,const Skyline& graph,const std::vector<int>& legal,
               std::vector<float>& logits)const{
    if(!horizon||graph.q.slot<pressure||graph.q.slot==6)return;
    Frontier front;
    if(!front.prepare(v,graph,horizon,effort,kind==5))return;
    int old=int(std::max_element(logits.begin(),logits.end())-logits.begin());
    const int ref=front.first(legal[old]);
    if(!ref||((kind!=3&&kind!=4)&&ref/8==horizon))return;
    std::vector<int> scores;
    for(int i:legal){
      int a=front.first(i);
      if(!a)return;
      scores.push_back(a);
    }
    auto gain=[&](int a){
      double u=a/8;
      if(kind==2&&u>0)u=1+.35*(u-1);
      if(kind==3)u+=.12*(a%8);
      if(kind==4)u+=.28*(a%8);
      return u;
    };
    // A completed triple and a newly exposed unknown may provide value
    // beyond the visible region. Apply a smaller correction in this case.
    double scale=bonus;
    if(kind==2&&(change(v,legal[old])>=2||graph.q.held[v.type[legal[old]]]==2))scale*=.35;
    for(size_t i=0;i<scores.size();++i)logits[i]+=float(scale*(gain(scores[i])-gain(ref)));
  }

  // Try to leave physical room for the next burst. A bonus may prefer
  // consecutive equal cards, immediate hits or a fully exposed group.
  // Never assume that an animation has completed, nor skip the risk gate.
  void accelerate(const Stats& q,const View& v,const std::vector<int>& legal,
                  std::vector<float>& logits,int previous)const{
    if(!pace||!influence||(only==1&&previous<0)||(only==2&&previous>=0))return;
    bool busy=q.slot>=3;
    for(size_t i=0;i<legal.size();++i){
      int t=v.type[legal[i]],c=q.held[t],f=q.free[t];
      bool complete=c+f>=3&&3-c<=CAP-q.slot;
      bool follow=previous==t;
      double merit=0;
      if(pace==1)merit=complete?(c==2?1.:c==1?.68:.22):0.;
      if(pace==2)merit=complete&&c>0?1.:0.;
      if(pace==3)merit=complete&&follow?1.:0.;
      if(pace==4)merit=complete?(follow?1.1:c==2?.82:c?.61:.35):0.;
      if(pace==5)merit=complete?(c==2?1.:c?.84:.64):0.;
      if(pace==6)merit=complete?(follow?1.:c==2?.8:c?.62:.25):0.;
      double confidence=pace==6?std::clamp((q.open-6.)*.08,0.,1.):
                        pace==4&&busy?.5:1.;
      logits[i]+=float(influence*merit*confidence);
    }
  }

  template<class Params>
  bool rank(const View& v,int kinds,const Params& cfg,std::vector<Candidate>& result,int previous=-1)const{
    Skyline graph;
    if(!graph.read(v,kinds))return false;
    const auto& q=graph.q;
    std::vector<int> legal;
    for(int i=0;i<graph.n;++i)if(v.lit[i]&&
        (q.held[v.type[i]]==2||(q.slot<CAP-1&&(cfg.relaxed||!q.hit))))legal.push_back(i);
    if(legal.empty())return false;
    if(legal.size()==1){result.push_back({legal.front(),1});return true;}
    std::vector<Moments> rows;
    // The client uses group markers (1000 for bright cards and 3000-level
    // for history). Only the partial order is meaningful. In particular
    // raw signed z and differences of raw z are not measured depths.
    View projection=v;
    for(int i=0;i<graph.n;++i)projection.pos[i].z=-graph.depth[i];
    for(int i=graph.n;i<graph.m;++i)projection.past[i-graph.n].z=-graph.depth[i];
    if(!graph.extract(projection,legal,rows))return false;
    if(cfg.model.district||other.district||third.district){
      if(router||pivot.model)throw std::runtime_error("router expects a fixed pair");
      for(size_t i=0;i<legal.size();++i)
        graph.neighborhood(v,legal[i],rows[i].neighbors);
    }
    if(cfg.model.supply||other.supply||third.supply){
      if((cfg.model.tactical&&!cfg.model.supply)||(other.tactical&&!other.supply)||
         (third.tactical&&!third.supply)||capacityMode||risk||messages||alternative.model||!cfg.relaxed)
        throw std::runtime_error("incompatible supply features");
      for(size_t i=0;i<legal.size();++i)
        Supply::describe(q,graph.option[legal[i]],graph.topo,rows[i].proof);
    }else if(cfg.model.capacity||other.capacity||third.capacity||capacityMode){
      if((cfg.model.tactical&&!cfg.model.capacity)||(other.tactical&&!other.capacity)||
         (third.tactical&&!third.capacity)||risk||messages||alternative.model||!cfg.relaxed)
        throw std::runtime_error("incompatible capacity features");
      Space window{};
      window.read(v,graph);
      for(size_t i=0;i<legal.size();++i)window.describePick(legal[i],rows[i].proof);
    }else if(cfg.model.tactical||other.tactical||third.tactical)
      for(size_t i=0;i<legal.size();++i)prospects(q,graph.option[legal[i]],rows[i].proof);
    std::vector<float> secondary,tertiary;
    // A calibrated policy can use corrected depth features while policies
    // trained directly on observations consume the original, unmodified rows.
    if(pair&&!correctAll)secondary=score(other,rows);
    if(trio&&!correctAll)tertiary=score(third,rows);
    if(cfg.restore)cfg.estimator.correct(rows,cfg.restore,cfg.gain);
    const bool switched=stage.choose(v,graph);
    if(pair&&correctAll)secondary=score(switched&&later?*later:other,rows);
    const bool combine=trio&&!stage.mode;
    if(combine&&correctAll)tertiary=score(third,rows);
    Links links;
    if(messages&&!links.build(v,graph,legal))return false;
    const auto& primary=switched?third:cfg.model;
    auto first=score(primary,rows,messages.get(),&links,strength);
    if(router){
      if(!cfg.model.capacity||cfg.restore!=1||cfg.gain!=1||cfg.model.context)
        throw std::logic_error("routing needs a depth-corrected capacity model");
      router->blend(rows,first,secondary,cfg.temperature);
    }else if(pair){
      if(pivot.model&&(!cfg.model.capacity||cfg.restore!=1||cfg.gain!=1||cfg.model.context||
                       cfg.temperature!=1.3))
        throw std::logic_error("unexpected primary for disagreement model");
      auto a=pivot.model?first:std::vector<float>{};
      auto b=pivot.model?secondary:std::vector<float>{};
      scale(first,cfg.temperature,merger);scale(secondary,cfg.temperature,merger);
      if(combine)scale(tertiary,cfg.temperature,merger);
      for(size_t k=0;k<first.size();++k){
        first[k]=float((first[k]+ratio*secondary[k]+(combine?weight*tertiary[k]:0.))/
                       (1.+ratio+(combine?weight:0.)));
      }
      if(pivot.model)pivot.apply(v,graph,legal,rows,a,b,first);
    }
    std::vector<float> raw;
    if((risk&&q.slot>=2)||aid.enabled(graph))raw=first;
    if(capacityMode&&q.slot>=pressure){
      for(int j=0;j<int(rows.size());++j){
        auto z=rows[j].proof;
        float essential=z[18]+z[19]+z[20];
        float one=z[21]+z[22]+z[23],two=z[24]+z[25]+z[26];
        float price=capacityMode==1?one+two:capacityMode==2?one:capacityMode==3?two:
                    capacityMode==4?z[23]+z[26]:z[21]+z[24];
        first[j]-=float(bonus)*essential+sparePrice*price;
      }
    }
    if(comparison.mode==2)raw=first;
    if(settle.rule)settle.apply(v,graph,legal,first);
    if(peek.rule)peek.apply(v,graph,legal,first);
    if(cascade.rule)cascade.apply(v,graph,legal,first,rates);
    if(aid.rule)aid.apply(v,graph,legal,raw,first);
    if(cushion.flags)cushion.apply(v,graph,legal,first);
    accelerate(q,v,legal,first,previous);
    if(horizon){
      if(pair&&merger==1)throw std::runtime_error("frontier requires logits");
      protect(v,graph,legal,first);
    }
    if(routes.price)routes.apply(v,graph,legal,first);
    if(draw.mode)draw.apply(v,graph,legal,first);
    if(future.depth)future.apply(v,graph,legal,first);
    if(risk&&!raw.empty()){
      RiskInputs inputs;
      if(inputs.collect(v,graph,legal,rows,raw)){
        auto pred=risk->predict(inputs.rows);
        float base=RiskNet::benefit(pred[inputs.best],inputs.maximum,riskMode);
        for(size_t j=0;j<legal.size();++j)if(inputs.known[j]/8==inputs.maximum){
          float value=RiskNet::benefit(pred[j],inputs.maximum,riskMode);
          first[j]+=float(riskGain*(value-base));
        }
      }
    }
    std::vector<int> order(legal.size());std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int i,int j){return first[i]>first[j];});
    double total=0;
    for(int k:order){
      double prior=pair&&merger==1?double(first[k]):
                     std::exp((first[k]-first[order.front()])/(pair?1.:cfg.temperature));
      result.push_back({legal[k],float(prior)});total+=prior;
    }
    for(auto& c:result)c.prior=float(c.prior/total);
    if(exposure.net)exposure.apply(v,graph,legal,rows,result);
    if(alternative.model)alternative.apply(v,graph,legal,rows,result);
    if(comparison.model)comparison.intervene(v,graph,legal,rows,result,raw,cfg.temperature);
    if(veto&&q.slot>=begin){
      auto safe=[&](const Candidate& c){
        int t=v.type[c.tile];
        if(exit(q,t))return true;
        if(veto==1)return false;
        // A reveal has option value. Permit it if a newly lit dim card
        // would give a way out, or if we cannot certify its contents.
        const auto& a=graph.option[c.tile];
        Stats after=q;
        for(int k=0;k<a.n;k++)if(a.blockers[k]==1){
          if(!a.visible[k]||veto==3)return true;
          ++after.free[a.label[k]];
        }
        return exit(after,t);
      };
      if(!safe(result.front())){
        auto choice=std::find_if(result.begin()+1,result.end(),safe);
        if(choice!=result.end())std::rotate(result.begin(),choice,choice+1);
      }
    }
    return true;
  }

  // For any subset in any order, the number of letters t left over is
  // (initial[t]+accepted[t])%3. Its maximum is min(2,initial[t]+planned[t]).
  // This checks even missed taps, on the assumption of no duplicate taps.
  static bool robust(const View& v,const std::vector<int>& line,int add){
    int counts[K]={},worst=0;
    for(int t:v.bar)++counts[t];
    for(int i:line)++counts[v.type[i]];
    ++counts[v.type[add]];
    for(int n:counts)worst+=std::min(n,2);
    return worst<CAP;
  }

  // Conservative bound on the prefix the client could press without
  // waiting for a triple to disappear, starting from a *settled* tray.
  // It is a scheduling hint. Actual acceptance and animation checks
  // remain exclusively with Player, which may send a shorter prefix.
  static bool fits(const View& v,const std::vector<int>& line,int add){
    const int t=v.type[add],held=int(std::count(v.bar.begin(),v.bar.end(),t));
    int count=0;
    for(int i:line)count+=v.type[i]==t;
    if(held+count>=3)return false;
    const int used=int(v.bar.size()+line.size());
    if(used<CAP-1)return true;
    if(used>=CAP)return false;
    return held==2||(held+count==2&&count==int(line.size()));
  }

  // Test how much fresh evidence the last tap could bring. Do not infer
  // the type or exact footprint of an unobserved tile.
  static int change(const View& v,int i){
    if(v.pile[i]>0)return 3;
    if(v.pile[i]==-1)return 0;
    auto p=v.pos[i];
    int score=0;
    for(const auto& f:v.fog)
      if(std::abs(f[0]-p.x-2)<8&&std::abs(f[1]-p.y-2)<8)return 3;
    for(int j=0;j<int(v.pos.size());++j)if(!v.lit[j]&&Board::overlap(p,v.pos[j])){
      bool opens=true;
      for(int k=0;k<int(v.pos.size());++k)
        if(k!=i&&v.pos[k].z>v.pos[j].z&&Board::overlap(v.pos[k],v.pos[j])){opens=false;break;}
      if(opens)return 2;
      score=1;
    }
    return score;
  }

  // Project one public turn. We never rely on the identity of newly exposed
  // cards. An originally dim card can stop the sequence, never join it.
  bool advance(View& v,int i)const{
    if(chain<4&&v.pile[i]>0)return false;
    const auto picked=v.pos[i];
    const int t=v.type[i];
    if(chain==1){
      if(v.pile[i]!=-1){
        for(auto f:v.fog)if(std::abs(f[0]+2-picked.x-4)<8&&std::abs(f[1]+2-picked.y-4)<8)return false;
        for(int j=0;j<int(v.pos.size());++j)
          if(!v.lit[j]&&Board::overlap(picked,v.pos[j]))return false;
      }
    }
    int n=int(v.bar.size());v.bar.push_back(0);
    bool hit=insertBar(v.bar.data(),n,t);v.bar.resize(n);
    if(n>=CAP||n>stop)return false;
    if(hit)v.cleared[t]+=3;
    v.past.push_back(picked);v.pastType.push_back(t);
    v.pos.erase(v.pos.begin()+i);v.type.erase(v.type.begin()+i);
    v.lit.erase(v.lit.begin()+i);v.pile.erase(v.pile.begin()+i);
    for(int j=0;j<int(v.pos.size());++j)if(!v.lit[j]&&picked.z>v.pos[j].z&&Board::overlap(picked,v.pos[j])){
      bool blocked=false;
      for(auto s:v.pos)if(s.z>v.pos[j].z&&Board::overlap(s,v.pos[j])){blocked=true;break;}
      if(!blocked){
        if(chain<=2)return false;
        v.lit[j]=1;
      }
    }
    return !v.pos.empty();
  }

  // An already certified set of bright targets can be taken in any
  // order. Grouping triples starts their animation sooner while preserving
  // the set removed, remaining multiset and next observation in the judge.
  template<class Result>
  void schedule(const View& v,Result& result)const{
    if(!ordering||result.line.size()<2)return;
    auto& line=result.line;
    if(ordering>=3){
      auto ordered=Timing::arrange(v,line,ordering==4);
      if(ordered.front()!=line.front()){
        auto& c=result.c;
        auto chosen=std::find_if(c.begin(),c.end(),[&](const auto& x){return x.tile==ordered.front();});
        if(chosen==c.end())return;
        std::rotate(c.begin(),chosen,chosen+1);
      }
      line=std::move(ordered);
      return;
    }
    int have[K]={},count[K]={},index[K];
    std::fill_n(index,K,100);
    for(int t:v.bar)++have[t];
    for(int j=0;j<int(line.size());++j){
      int t=v.type[line[j]];++count[t];index[t]=std::min(index[t],j);
    }
    const int first=line.front();
    // Reorder a whole group, or keep the selected first action fixed.
    std::vector<int> ordered;
    const int begin=ordering==2;
    if(begin){ordered.push_back(first);int t=v.type[first];have[t]=(have[t]+1)%3;--count[t];}
    while(true){
      int k=-1;
      for(int t=0;t<K;++t){
        if(count[t]+have[t]<3)continue;
        if(k<0||have[t]>have[k]||(have[t]==have[k]&&index[t]<index[k]))k=t;
      }
      if(k<0)break;
      for(int j=begin;j<int(line.size())&&have[k]<3;++j){
        int i=line[j];
        if(v.type[i]!=k||std::find(ordered.begin(),ordered.end(),i)!=ordered.end())continue;
        ordered.push_back(i);++have[k];--count[k];
      }
      if(have[k]!=3)throw std::logic_error("inconsistent schedule");
      have[k]=0;
    }
    for(int i:line)if(std::find(ordered.begin(),ordered.end(),i)==ordered.end())ordered.push_back(i);
    if(ordered.size()!=line.size())throw std::logic_error("schedule length");
    if(first!=ordered.front()){
      auto& c=result.c;
      auto chosen=std::find_if(c.begin(),c.end(),[&](const auto& x){return x.tile==ordered.front();});
      if(chosen==c.end())return; // At six slots only an immediate hit is legal.
      std::rotate(c.begin(),chosen,chosen+1);
    }
    line=std::move(ordered);
  }

  template<class Params,class Result>
  bool choose(const View& original,int kinds,const Budget& bud,Result& result,const Params& cfg,
              Trail* trail=nullptr)const{
    if(!orientation)return oriented(original,kinds,bud,result,cfg,trail);
    if(!trail)throw std::logic_error("orientation needs its own client");
    View view;
    std::vector<int> map;
    if(!trail->frame.project(original,orientation,view,map))return false;
    if(trail->frame.reset&&trail->until)trail->drop();
    if(!oriented(view,kinds,bud,result,cfg,trail))return false;
    for(auto& c:result.c)c.tile=map.at(c.tile);
    for(int& j:result.line)j=map.at(j);
    if(result.line.size()!=1)throw std::logic_error("unconfirmed orientation");
    trail->frame.remember(original,result.line.front());
    return true;
  }
  template<class Params,class Result>
  bool oriented(const View& original,int kinds,const Budget& bud,Result& result,const Params& cfg,
                Trail* trail)const{
    if(!cfg.quick||!bud.blindMode||bud.afterItem||original.mixed||original.moves||original.shuffles||
       original.undos||original.held>=0||int(original.past.size())>=cfg.quick||
       std::any_of(original.out.begin(),original.out.end(),[](int n){return n!=0;}))return false;
    if(!review.projected()&&review.request(original,kinds))return false;
    bool active=false;
    if(protectOrder.period||substitute.depth){
      if(!trail)throw std::logic_error("continuation needs a client");
      active=trail->resume(original);
      if(active&&protectOrder.finished(original)){trail->drop();active=false;}
      if(active&&review.rule>=13)return false;
    }
    if(lens||(partial&&std::find(original.type.begin(),original.type.end(),UNKNOWN)!=original.type.end())){
      View view;
      std::vector<int> id;
      if(!Lens::project(original,lens,partial,view,id)||!decide(view,kinds,bud,result,cfg,nullptr,trail,active))return false;
      for(auto& c:result.c)c.tile=id[c.tile];
      for(auto& j:result.line)j=id[j];
      result.left=std::max(double(result.left),double(original.pos.size()));
      return true;
    }
    return decide(original,kinds,bud,result,cfg,nullptr,trail,active);
  }

  template<class List>
  int reserveIfSupported(const View& v,int kinds,const List& order)const{
    int i=reserve.nominate(v,kinds,order);
    if(i>=0&&keep.depth&&!keep.permits(v,kinds,order.front().tile,i))return -1;
    return i;
  }

  template<class Params,class Result>
  bool decide(const View& original,int kinds,const Budget& bud,Result& result,const Params& cfg,
              std::vector<Pause::Row>* examples=nullptr,Trail* trail=nullptr,bool active=false)const{
    if(review.projected()&&review.request(original,kinds)){
      if(protectOrder.period&&trail)trail->begin(original,protectOrder.period);
      return false;
    }
    if(!rank(original,kinds,cfg,result.c))return false;
    if(advice.reader)advice.adjust(original,kinds,result.c);
    int proposed=active&&(protectOrder.complete||substitute.depth)&&trail?trail->follow(original,result.c):-1;
    if(proposed<0&&defer.flags&&trail){
      Frontier::Set both=0;
      proposed=defer.nominate(original,kinds,result.c,both);
      if(proposed>=0&&both){
        trail->begin(original,2);
        trail->commit(original,proposed,both);
      }
    }
    if(proposed<0){
      Frontier::Set plan=0;
      proposed=tight.criterion?tight.nominate(original,kinds,result.c,&plan):-1;
      if(proposed>=0){
        if(protectOrder.period&&trail){
          trail->begin(original,protectOrder.period);
          if(protectOrder.complete)trail->commit(original,proposed,plan);
        }
        if(review.rule==13){result.c.clear();return false;}
      }else if(protectOrder.flags&&(active||!protectOrder.period)){
        proposed=protectOrder.next(original,result.c);
      }
    }
    if(proposed<0&&!active&&substitute.depth&&trail){
      Frontier::Set plan=0;
      proposed=substitute.nominate(original,kinds,result.c,&plan);
      if(proposed>=0){
        trail->begin(original,2);
        trail->commit(original,proposed,plan);
      }
    }
    if(proposed<0&&reserve.horizon)proposed=reserveIfSupported(original,kinds,result.c);
    if(proposed<0&&!active&&precedence.gain)
      proposed=precedence.nominate(original,kinds,result.c);
    bool wait=false;
    if(proposed<0&&!active&&uncertainty.depth)
      proposed=uncertainty.nominate(original,result.c,wait);
    if(proposed>=0){
      auto it=std::find_if(result.c.begin(),result.c.end(),[&](const auto& x){return x.tile==proposed;});
      if(it==result.c.end())throw std::logic_error("missing request nominee");
      std::rotate(result.c.begin(),it,it+1);
    }
    result.left=std::max(int(original.pos.size()),240-int(original.past.size()));
    int chosen=result.c.front().tile;
    result.line={chosen};
    if(wait||!chain||bud.most<2||span<2)return true;
    // A live commitment must see the next observed board. Never start a
    // commitment on a projected board, even if the proposed tile matches.
    if(batchCap&&(active||proposed>=0||int(original.bar.size())>=batchCap))return true;
    View v=original;
    std::vector<int> id(v.pos.size());std::iota(id.begin(),id.end(),0);
    const int limit=std::min(span,bud.most);
    float running=0;
    BatchPlanner::Best best;
    while(int(result.line.size())<limit){
      const size_t before=v.bar.size();
      const int prev=v.type[chosen];
      const int risk=sense?change(v,chosen):0;
      if(!advance(v,chosen))break;
      if(batchCap&&int(v.bar.size())>=batchCap)break;
      if(burst==3&&v.bar.size()<before)break;
      id.erase(id.begin()+chosen);
      std::vector<Candidate> next;
      if(!rank(v,kinds,cfg,next,prev))break;
      if(batchCap&&v.bar.size()>=3){
        if(defer.flags){
          Frontier::Set proposedGroup=0;
          if(defer.nominate(v,kinds,next,proposedGroup)>=0)break;
        }
        if(tight.criterion&&tight.nominate(v,kinds,next)>=0)break;
        if(!protectOrder.period&&protectOrder.flags&&protectOrder.next(v,next)>=0)break;
        if(reserve.horizon&&reserveIfSupported(v,kinds,next)>=0)break;
        if(substitute.depth&&substitute.nominate(v,kinds,next)>=0)break;
      }
      if(precedence.gain&&precedence.nominate(v,kinds,next)>=0)break;
      if(uncertainty.depth){
        bool observe=false;
        if(uncertainty.nominate(v,next,observe)>=0||observe)break;
      }
      chosen=next.front().tile;
      int j=id[chosen];
      if(!original.lit[j]||!robust(original,result.line,j))break;
      if(burst&&!fits(original,result.line,j))break;
      if(burst==2&&original.bar.size()+result.line.size()>=CAP-1)break;
      const int held=int(std::count(v.bar.begin(),v.bar.end(),v.type[chosen]));
      if(held!=2){
        if((sense==1&&risk==3)||(sense==2&&risk>=2)||(sense==3&&risk&&v.bar.size()>=4)||
           (sense==4&&v.bar.size()>=4)||(sense==5&&v.bar.size()>=3&&held==0))break;
      }
      if(next.size()>1&&next[0].prior-next[1].prior<margin*.01f)break;
      if(chain==5&&original.type[j]!=original.type[result.line.back()])break;
      if(pause.net||examples||batch.net){
        auto row=Pause::encode(original,result.c,result.line,v,id,next);
        if(examples)examples->push_back(row);
        if(pause.net&&pause.stop(row,running))break;
        if(batch.net)batch.observe(best,int(result.line.size())+1,row);
      }
      result.line.push_back(j);
    }
    if(batch.net){
      if(best.selected>int(result.line.size()))throw std::logic_error("invalid batch prefix");
      result.line.resize(best.selected);
    }
    schedule(original,result);
    return true;
  }
};
} // namespace lane
