// GPU counterpart of skyline.hpp. The simulator projects geometry first.
// All per-suit statistics are functions of known faces and public history.
#define SC __device__ __forceinline__
struct Roof {
  struct Part {
    int left,top,right,bottom,size,gone,open,stack,level,slope,repeat;
  };
  Part parts[288];
  int up[288],tag[288],piece[288],high[288],fog[288],links[288];
  int fogs,mist,peak,groups,piles,known,types,changes[2];
  Topology topo;

  SC int leader(int j){
    while(true){
      int p=atomicAdd(up+j,0);if(p==j)return j;
      j=p;
    }
  }
  SC void join(int i,int j){
    for(;;){
      i=leader(i);j=leader(j);if(i==j)return;
      int a=max(i,j),b=min(i,j);
      if(atomicCAS(up+a,a,b)==a)return;
    }
  }
  SC static bool overlaps(Surface a,Surface b){return abs(a.x-b.x)<8&&abs(a.y-b.y)<8;}
  SC void project(const Game& g,int* gone,int* active,int* seen,int* footprint,
                  int* exposed,int* shade,int& dimmer,Stats& s,int* counts){
    int i=threadIdx.x;
    if(i==0)fogs=mist=peak=groups=piles=known=types=changes[0]=0;
    if(i<288){
      parts[i]=Part{128,128,0,0,0,0,0,0,0,0,0};
      up[i]=i;piece[i]=0;tag[i]=-1;
    }
    for(int k=i;k<sizeof(Topology)/sizeof(int);k+=blockDim.x)((int*)&topo)[k]=0;
    __syncthreads();
    bool met=i<g.n&&(gone[i]||seen[i]);
    bool showing=met&&!gone[i],bright=showing&&!active[i];
    Surface p{};
    if(met){
      p=Surface::unpack(g.cells[i].load);
      if(!showing)p.pile=0;
      tag[i]=g.cells[i].kind;
      piece[i]=p.pack();
      if(p.pile){atomicAdd(&piles,1);atomicAdd(&known,p.pile);}
    }else if(i<g.n){
      // Only a fully uncovered quarter of an otherwise unrecognized card
      // contributes a fog marker. The hidden face and pile length are not used.
      unsigned long long area=0;
      for(int j=0;j<g.n&&area!=~0ull;++j)area|=cover(footprint[j],footprint[i]);
      int bits=0;
      for(int q=0;q<4;++q)
        if(!(area&(0x0f0f0f0full<<((q&1)*4+(q>>1)*32))))bits|=1<<q;
      if(bits){
        fog[atomicAdd(&fogs,1)]=(footprint[i]&16383)+(bits<<14);
        atomicAdd(&mist,__popc(bits));
      }
    }
    __syncthreads();
    int count=0,rep=0,slope=0,line=0,diagonal=0,same=0,blocked=0,dim=0;
    int deepest=0;
    bool accessible=false;
    if(met){
      for(int j=0;j<g.n;++j)if(tag[j]>=0&&j!=i){
        const Surface a=Surface::unpack(piece[j]);
        if(!overlaps(a,p))continue;
        if(j<i)join(i,j);
        if(a.depth>=p.depth)continue;
        int u=abs(a.x-p.x),v=abs(a.y-p.y);
        ++count;rep+=!u&&!v;slope+=u+v==1;diagonal+=u==4&&v==4;line+=u+v==4;
        same+=tag[i]==tag[j];
        if(!gone[j]){++blocked;dim+=active[j]!=0;}
        deepest=max(deepest,a.depth);
      }
      if(showing&&!bright){
        const int t=tag[i];atomicAdd(&s.dim[t],1);atomicAdd(&s.known,1);
        if(!dim&&blocked){
          if(blocked==1)atomicAdd(&s.near[t],1);
          shade[i]=blocked;accessible=true;
        }
      }
      // All upper layers of a past or bright card have been observed.
      // Dim faces may have additional unknown upper cards.
      links[i]=1+deepest;
      if(showing&&dim)atomicExch(changes,1);
    }
    // Emit visible children in simulator row order. An atomic append here
    // changes the summation order in feature 49, and in a capped list it
    // could even change which six children are retained. Reuse the ten warp
    // counters before the action list is built. Each block has 320 lanes.
    const unsigned ready=__ballot_sync(~0u,accessible);
    if((i&31)==0)counts[i>>5]=__popc(ready);
    __syncthreads();
    int slot=__popc(ready&((1u<<(i&31))-1u));
    for(int j=0;j<i/32;++j)slot+=counts[j];
    if(accessible)exposed[slot]=i;
    if(i==319)dimmer=slot;
    __syncthreads();
    // A dim parent can itself have an unrecognized ancestor. Recompute
    // depths on the observed graph until unchanged. The original rank of
    // two overlapping faces is used only to tell which is on top.
    for(int pass=0;pass<g.n&&changes[pass&1];++pass){
      const int next=(pass+1)&1;
      if(!i)changes[next]=0;
      int h=1;
      if(showing&&dim)for(int j=0;j<g.n;++j)if(tag[j]>=0){
        auto a=Surface::unpack(piece[j]);
        if(a.depth<p.depth&&overlaps(a,p))h=max(h,1+links[j]);
      }
      __syncthreads();
      if(showing&&dim&&links[i]!=h){links[i]=h;atomicExch(changes+next,1);}
      __syncthreads();
    }
    int r=0;
    if(met){
      r=i;while(up[r]!=r)r=up[r];
      if(i==r)atomicAdd(&groups,1);
      p.depth=links[i];
      piece[i]=p.pack();
      auto& c=parts[r];
      atomicMin(&c.left,p.x);atomicMax(&c.right,p.x);
      atomicMin(&c.top,p.y);atomicMax(&c.bottom,p.y);
      atomicAdd(&c.size,1);atomicAdd(&c.gone,int(!showing));atomicAdd(&c.open,int(bright));
      atomicMax(&c.stack,p.pile);atomicMax(&c.level,p.depth);
      atomicAdd(&c.slope,slope);atomicAdd(&c.repeat,rep);atomicMax(&peak,p.depth);
    }
    if(i<K&&(s.took[i]||s.free[i]||s.dim[i]))atomicAdd(&types,1);
    __syncthreads();
    if(met){
      up[i]=r;
      auto& c=parts[r];
      int top=c.stack||c.slope?c.level+c.stack:
         c.level>=6||c.size>=15?max(c.level,23):c.size>=10?max(c.level,5):max(c.level,3);
      int h=high[i]=p.pile?p.pile+1:max(1,top-p.depth+1);
      topo.put(tag[i],h);
      if(bright){
        atomicMax(&s.h,h);atomicMax(&s.tall[tag[i]],h);
        links[i]=count+(rep<<6)+(diagonal<<12)+(line<<18)+(same<<24);
      }
    }
    if(!i){
      s.types=max(15,types);
      s.left=max(s.open+s.known+known,240-g.n+s.left);
    }
    __syncthreads();
    if(bright){
      int n=0,freed=0,hidden=p.pile>0;
      n=freed=hidden;
      for(int k=0;k<dimmer;++k){
        int u=exposed[k];
        if(cover(piece[i],piece[u])&&n<6){++n;freed+=shade[u]==1;}
      }
      int weight=load(high[i],n);
      topo.offer(s,tag[i],high[i],weight,n,freed,hidden);
    }
    __syncthreads();
  }
  SC static int load(int h,int n){
    return 5*(h<2?0:h<=3?1:h<=6?2:h<=10?3:h<=16?4:6)+min(n,4);
  }
  SC void render(int i,int n,int* gone,int* active,int* exposed,int* shade,int dimmer,
                 const Stats& s,float* f){
    const Surface p=Surface::unpack(piece[i]);
    const Part& c=parts[up[i]];
    Action a;
    a.type=tag[i];a.h=high[i];a.n=0;
    if(p.pile){
      a.n=1;a.blockers[0]=1;a.visible[0]=0;a.label[0]=-1;a.childH[0]=p.pile;
    }
    for(int k=0;k<dimmer&&a.n<6;++k){
      int u=exposed[k];
      if(!cover(piece[i],piece[u]))continue;
      int j=a.n++;
      a.blockers[j]=shade[u];a.visible[j]=1;a.label[j]=tag[u];a.childH[j]=high[u];
    }
    a.load=load(a.h,a.n);
    describe(s,a,f);topo.encode(s,a,f);
#ifdef LANE_SUPPLY
    Supply::describe(s,a,topo,f+192);
#elif defined(LANE_TACTICAL)
    prospects(s,a,f+192);
#endif
    float* z=f+128;
    z[0]=c.size/120.f;z[1]=c.gone/120.f;z[2]=c.open/20.f;
    z[3]=c.level/24.f;z[4]=c.slope*.1f;z[5]=c.repeat*.005f;
    z[6]=(c.right-c.left)/56.f;z[7]=(c.bottom-c.top)/64.f;
    z[8]=c.stack||c.slope;z[9]=c.size>=15;z[10]=c.level>=5;
    z[11]=p.depth*.05f;z[12]=(c.level-p.depth)*.05f;
    int eid=links[i];
    z[13]=(eid&63)*.05f;z[14]=groups*.1f;
    z[15]=peak*.05f;z[16]=piles*.5f;z[17]=known*.05f;
    z[18]=(c.size-c.gone)*.025f;
    z[19]=((eid>>6)&63)*.1f;z[20]=((eid>>12)&63)*.1f;
    z[21]=((eid>>18)&63)*.1f;z[22]=((eid>>24)&63)*.25f;
    z[23]=c.level==p.depth;
    int x=min(p.x,56-p.x);
    z[24]=x/28.f;z[25]=p.y/64.f;z[26]=p.depth/24.f;
    z[27]=p.pile*.1f;z[28]=p.pile>0;z[29]=p.pile==1;
    int played=0;
    for(int j=0;j<K;++j)played+=s.took[j];
    z[30]=played/200.f;z[31]=(s.open+s.known)/40.f;
    z[32]=x<=4;z[33]=p.y>=48;z[34]=p.y<8;z[35]=mist/18.f;
    for(int k=36;k<56;++k)z[k]=0;
    for(int k=0;k<fogs;++k){
      int blur=fog[k];
      for(int j=0;j<4;++j)if(blur>>(14+j)&1){
        int dx=2*((blur&127)+4*(j&1)-p.x)-4,dy=2*(((blur>>7)&127)+4*(j>>1)-p.y)-4;
        int r=dx*dx+dy*dy;
        z[36]+=(r<=192)*.5f;z[37]+=(r<=512)*.25f;z[38]+=(r<=1280)*.125f;
      }
    }
#ifdef LANE_DISTRICT
    District local{};
#endif
    for(int u=0;u<n;++u)if(u!=i&&tag[u]>=0){
      const Surface v=Surface::unpack(piece[u]);
      int dx=p.x-v.x,dy=p.y-v.y,r=dx*dx+dy*dy;
#ifdef LANE_DISTRICT
      local.put(s,a.type,tag[u],dx,dy,high[u]-high[i],v.depth-p.depth);
#endif
      const int same=tag[u]==a.type,mirror=p.x+v.x==56&&!dy;
      if(!gone[u]){
        const int free=!active[u];
        if(free&&v.pile){z[39]+=.5f;z[40]+=same;}
        z[41]+=mirror&&free;
        z[42]+=(r<=144&&free)*.25f;z[43]+=(r<=144&&!free)*.25f;
        z[44]+=(r<=512)*.0625f;
        z[45]+=same&&r<=144;z[46]+=(same&&r<=512)*.5f;
        z[47]+=(same&&abs(v.depth-p.depth)<=1)*.5f;
      }else{
        z[48]+=mirror*.0625f;z[49]+=(!dx&&!dy)*.1f;
        z[50]+=(r<64)*.05f;z[51]+=(r<=144)*.025f;
        z[52]+=(same&&r<=144)*.5f;z[53]+=(same&&r<=512)*.25f;
        z[54]+=(same&&v.depth==p.depth)*.5f;z[55]+=(same&&abs(v.depth-p.depth)<=2)*.25f;
      }
    }
#ifdef LANE_DISTRICT
    local.describe(s,a.type,f+224);
#endif
    int clear=s.took[a.type];
    z[56]=clear/15.f;z[57]=clear>=12;z[58]=clear>=15;z[59]=z[53]>0&&f[18]>0;
    z[60]=z[28]>0&&f[18]>0;z[61]=z[28]>0&&f[27]>0;
    z[62]=z[28]>0&&f[27]==0;z[63]=z[36]>0&&f[64]>0;
  }
};
#undef SC
