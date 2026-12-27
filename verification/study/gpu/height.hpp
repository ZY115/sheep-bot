// Contextual correction to uncertain geometry. Only the reconstructed inputs
// enter. A small fixed allowlist prevents changing faces or the actual tray.
#pragma once
#include "belief.hpp"
namespace lane {
struct Height {
  static constexpr int width=32;
  static constexpr int field[width]={0,12,13,40,41,42,43,44,45,46,47,48,49,50,51,64,
                                  68,69,74,75,83,85,87,88,93,96,97,98,102,103,120,121};
  float cap[width],w[Features][64],bias[64],local[64][64],b[64],pool[128][64],
        out[64][width],offset[width];
  bool load(const char* path){
    FILE* f=std::fopen(path,"rb");
    if(!f)return false;
    char tag[4];int labels[width];
    static_assert(sizeof(Height)==4*(width+Features*64+64+64*64+64+128*64+64*width+width));
    bool ok=std::fread(tag,1,4,f)==4&&!std::memcmp(tag,"HG01",4)&&
            std::fread(labels,1,sizeof labels,f)==sizeof labels&&!std::memcmp(labels,field,sizeof labels)&&
            std::fread(this,1,sizeof *this,f)==sizeof *this&&std::fgetc(f)==EOF;
    std::fclose(f);return ok;
  }
  void correct(std::vector<Moments>& rows,int mode,float strength)const{
    std::vector<std::array<float,64>> embeddings(rows.size());
    float summary[128]={};
    for(size_t i=0;i<rows.size();++i){
      auto* h=embeddings[i].data();
      Player::layer(rows[i].sum,w,bias,h);
      for(int j=0;j<64;++j){
        summary[j]+=h[j]*.0625f;
        summary[j+64]=std::max(summary[j+64],h[j]);
      }
    }
    float base[64];std::memcpy(base,b,sizeof b);
    Player::accumulate(summary,pool,base);
    for(size_t i=0;i<rows.size();++i){
      float h[64],delta[width];auto& x=rows[i].sum;
      Player::layer(embeddings[i].data(),local,base,h);
      std::memcpy(delta,offset,sizeof delta);
      for(int j=0;j<64;++j)for(int k=0;k<width;++k)delta[k]+=h[j]*out[j][k];
      for(int j=0;j<width;++j){
        const int f=field[j];
        const bool depth=f==12||(40<=f&&f<=44)||f==74||f==83||f==87||f==96||f==97||f==98;
        if((mode==1&&!depth)||(mode==3&&!(depth||f==0||f==13)))continue;
        const float corrected=std::clamp(x[f]+delta[j],0.f,cap[j]);
        x[f]+=strength*(corrected-x[f]);
      }
    }
  }
};
} // namespace lane
