// Re-observation policy. Score only the additional taps of an existing
// public plan. Never change the first choice or add a newly uncovered target.
#pragma once
#include "player.hpp"
#include "guess.hpp"
#include <fstream>
#include <memory>
#include <stdexcept>

namespace lane {
struct Pause {
  using Row=std::array<float,128>;
  struct Net {
    float w[128][64],bias[64],h[64][64],add[64],out[64][5],end[5];
    bool load(const char* file){
      static_assert(sizeof(Net)==(128*64+64+64*64+64+64*5+5)*4);
      std::ifstream f(file,std::ios::binary);char header[4];
      return f.read(header,4)&&!std::memcmp(header,"PS01",4)&&
             f.read(reinterpret_cast<char*>(this),sizeof *this)&&f.peek()==EOF;
    }
    std::array<float,5> predict(const Row& x)const{
      float a[64],b[64];
      Player::layer(x.data(),w,bias,a);
      Player::layer(a,h,add,b);
      std::array<float,5> z;
      std::copy_n(end,5,z.data());
      for(int i=0;i<64;++i)for(int k=0;k<5;++k)z[k]+=b[i]*out[i][k];
      // Six mutually exclusive outcomes. The zero reference logit means
      // immediate agreement. Sum disjoint classes for nested risk scores.
      const float m=std::max(0.f,*std::max_element(z.begin(),z.end()));
      float sum=std::exp(-m);
      for(float& p:z){p=std::exp(p-m);sum+=p;}
      for(float& p:z)p/=sum;
      const float separate=z[2]+z[3]+z[4],delayed=separate+z[1];
      return {delayed+z[0],delayed,separate,z[3],z[4]};
    }
  };
  std::shared_ptr<Net> net;
  int target=0;
  float limit=0.f;
  bool cumulative=false;

  template<class Option,class File>
  void load(Option option,File file){
    if(const char* path=file("STUDY_PAUSE")){
      net=std::make_shared<Net>();
      target=option("STUDY_DIVERGE",0);
      limit=.0001f*option("STUDY_CHANCE",500);
      cumulative=option("STUDY_ACCUMULATE",0)!=0;
      if(!net->load(path)||target<0||target>4||limit<0||limit>1)
        throw std::runtime_error("invalid pause model");
    }
  }
  bool stop(const Row& x,float& running)const{
    float risk=net->predict(x)[target];
    if(cumulative)running+=risk;else running=risk;
    return running>limit;
  }
  static void scores(float* x,const View& v,const std::vector<Candidate>& rank){
    auto& a=rank.front();
    const int t=v.type[a.tile];
    x[0]=a.prior;
    x[1]=rank.size()==1;
    x[2]=float(rank.size())/32.f;
    x[3]=rank.size()>1?rank[1].prior:0;
    x[4]=x[0]-x[3];
    x[5]=.0625f*std::log((a.prior+1.e-10f)/(x[3]+1.e-10f));
    x[6]=rank.size()>1&&v.type[rank[1].tile]==t;
    x[7]=rank.size()>2?rank[2].prior:0;
    for(auto& c:rank){
      const int u=v.type[c.tile];
      int count=int(std::count(v.bar.begin(),v.bar.end(),u));
      x[8]-=.5f*c.prior*std::log(c.prior+1.e-10f);
      x[9]+=c.prior*(u==t);
      x[10]+=c.prior*(count==2);
      x[11]+=c.prior*(count==1);
      x[12]+=c.prior*(v.pile[c.tile]>0);
      x[13]+=c.prior*(v.pile[c.tile]<0);
      x[14]+=c.prior*c.prior;
      x[15]+=c.prior*float(c.prior>.1f);
    }
  }

  // x: original public screen, v: projected after a planned prefix, map:
  // projected index -> original index. No true transition enters this encoder.
  static Row encode(const View& x,const std::vector<Candidate>& initial,
                    const std::vector<int>& line,const View& v,
                    const std::vector<int>& map,const std::vector<Candidate>& next){
    Row z{};
    scores(z.data(),x,initial);
    scores(z.data()+16,v,next);
    int j=next[0].tile,i=map[j],a=line.back(),t=x.type[i],u=x.type[a];
    auto& p=x.pos[i];auto& q=x.pos[a];
    auto near=[](const Pos& p,const Pos& q){
      return std::abs(p.x-q.x)<12&&std::abs(p.y-q.y)<12;
    };
    int free[K]{},bar[K]{},shade[K]{},now[K]{};
    for(int b:v.bar)++bar[b];
    for(int k=0;k<int(v.pos.size());++k){
      int b=v.type[k];
      if(v.lit[k]){
        ++free[b];
        if(!x.lit[map[k]])++now[b];
      }else ++shade[b];
    }
    z[32]=line.size()*.25f;z[33]=x.bar.size()*.25f;z[34]=v.bar.size()*.25f;
    z[35]=x.past.size()*.005f;z[36]=x.pos.size()*.025f;z[37]=x.fog.size()*.0625f;
    z[38]=x.bar.size()+line.size()>=6;z[39]=x.bar.size()+line.size()>v.bar.size();
    z[40+v.bar.size()]=1.f;
    z[47]=line.size()>=2;
    for(int k=0;k<K;++k){
      int count=free[k]+bar[k];
      z[48]+=bar[k]==2;z[49]+=bar[k]==1;
      z[50]+=(count>=3)*.25f;z[51]+=bar[k]==2&&free[k];
      z[52]+=bar[k]>0&&count<3;z[53]+=bar[k]>0&&count+shade[k]<3;
      z[54]+=now[k]*.5f;z[55]+=now[k]&&count>=3;
      z[56]+=now[k]&&bar[k];z[57]+=now[k]>0&&bar[k]==2;
      z[58]+=free[k]*.0625f;z[59]+=shade[k]*.0625f;
      z[60]+=(count>=3)*bar[k]*.5f;z[61]+=(count==2)*.25f;
      z[62]+=(count<3&&count+shade[k]>=3)*.25f;
      z[63]+=(count==1)*.125f;
    }
    auto position=[&](int k,int b){
      int r=x.type[k];
      z[b+0]=std::min(x.pos[k].x,56-x.pos[k].x)/28.f;z[b+1]=x.pos[k].y/64.f;
      z[b+2]=x.pile[k]>0;z[b+3]=x.pile[k]<0;
      z[b+4]=bar[r]==0;z[b+5]=bar[r]==1;z[b+6]=bar[r]==2;
      z[b+7]=free[r]*.5f;z[b+8]=shade[r]*.5f;z[b+9]=now[r]*.5f;
      z[b+10]=free[r]+bar[r]>=3;z[b+11]=free[r]+bar[r]+shade[r]>=3;
      for(auto& f:x.fog)if(std::abs(f[0]-x.pos[k].x-2)<8&&std::abs(f[1]-x.pos[k].y-2)<8)
        z[b+12]+=.25f;
      for(int m=0;m<int(x.pos.size());++m)if(m!=k&&near(x.pos[k],x.pos[m])){
        z[b+13]+=.125f;
        z[b+14]+=(!x.lit[m]&&Board::overlap(x.pos[k],x.pos[m]))*.5f;
        z[b+15]+=x.type[m]==r;
      }
    };
    position(i,64);position(a,80);
    z[96]=t==u;z[97]=near(p,q);z[98]=std::abs(p.x-q.x)/56.f;z[99]=std::abs(p.y-q.y)/64.f;
    z[100]=t==x.type[line[0]];z[101]=std::count(x.bar.begin(),x.bar.end(),t)*.5f;
    z[102]=std::count(x.bar.begin(),x.bar.end(),u)*.5f;
    z[103]=line.size()>=3;
    for(int k=0;k<int(initial.size());++k)if(initial[k].tile==i){
      z[104]=initial[k].prior;z[105]=k*.0625f;
      z[106]=k==1;z[107]=k<4;
    }
    for(auto& c:next){
      int m=map[c.tile];
      if(!x.lit[m]){z[108]+=c.prior;z[109]=std::max(z[109],c.prior);}
      z[110]+=c.prior*(x.type[m]==u);z[111]+=c.prior*near(q,x.pos[m]);
    }
    for(int k:line){
      z[112]+=x.type[k]==t;z[113]+=x.type[k]==u;
      z[114]+=near(x.pos[k],p);z[115]+=float(x.pile[k]>0);
      z[116]+=float(x.pile[k]<0);
      z[117]+=std::abs(x.pos[k].x-p.x)<8;
      for(auto& f:x.fog){
        int dx=std::abs(f[0]-x.pos[k].x-2),dy=std::abs(f[1]-x.pos[k].y-2);
        if(dx<8&&dy<8){z[118]+=.25f;z[119]+=(k==a)*.25f;}
        if(dx<6&&dy<6)z[120]+=.25f;
      }
      for(int m=0;m<int(x.pos.size());++m)if(!x.lit[m]&&Board::overlap(x.pos[k],x.pos[m])){
        z[121]+=.25f;z[122]+=(k==a)*.5f;z[123]+=x.type[m]==t;
      }
    }
    z[124]=v.bar.size()>=4&&bar[t]!=2;
    z[125]=v.bar.size()>=5&&bar[t]!=2;
    z[126]=z[118]>0||z[115]>0;z[127]=z[121]>0;
    return z;
  }
};
} // namespace lane
