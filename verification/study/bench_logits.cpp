// Exact scoring function used by the direct CPU policy. Measure synchronous
// requests starting from the same packed 192-column public input on the host.
#include "screen.hpp"
#include "gpu/player.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <vector>
using namespace std;
using Clock=chrono::steady_clock;
int main(int argc,char** argv){
  if(argc<7)return 2;
  lane::Player model{};
  if(!model.load(argv[1])||!model.publicInputs||model.context||model.tactical)return 3;
  vector<unsigned> offsets{0};
  vector<float> in;
  ifstream src(argv[2],ios::binary);
  int width;
  while(src.peek()!=EOF){
    src.read(reinterpret_cast<char*>(&width),4);
    if(!src||width<1||width>64)return 4;
    size_t n=in.size();in.resize(n+192*width);
    src.read(reinterpret_cast<char*>(in.data()+n),width*192*4);
    if(!src)return 5;
    offsets.push_back(offsets.back()+width);
  }
  const int m=int(offsets.size()-1),reps=stoi(argv[5]);
  if(!m||reps<1||filesystem::exists(argv[3])||filesystem::exists(argv[4]))return 6;
  auto calc=[&](int lo,int hi,float* output){
    for(int i=lo;i<hi;++i){
      const float* data=in.data()+192*i;
      output[i]=model.evaluate(data,nullptr,nullptr,data+128);
    }
  };
  vector<float> golden(offsets.back()),output(offsets.back());
  calc(0,int(offsets.back()),golden.data());
  ofstream dst(argv[3],ios::binary);
  dst.write(reinterpret_cast<char*>(golden.data()),golden.size()*4);dst.close();
  ofstream log(argv[4]);
  log<<"engine,batch,round,frames,rows,batches,us,checksum\n"<<setprecision(13);
  for(int k=6;k<argc;k++){
    int step=stoi(argv[k]);
    if(step<1||step>m)return 7;
    int frames=m/step*step;
    for(int jobs:{1,8,16}){
      auto trial=[&](){
        for(int start=0;start<frames;start+=step){
          int a=offsets[start],b=offsets[start+step];
          if(jobs==1){calc(a,b,output.data());continue;}
          sheep::team(jobs,[&](int i){calc(a+(b-a)*i/jobs,a+(b-a)*(i+1)/jobs,output.data());});
        }
      };
      trial(); // includes creation of the resident workers
      for(int r=0;r<reps;r++){
        auto begin=Clock::now();
        trial();
        double us=chrono::duration<double,micro>(Clock::now()-begin).count();
        double check=0;
        for(int j=0;j<int(offsets[frames]);++j){
          if(golden[j]!=output[j])return 8;
          check+=output[j];
        }
        log<<"cpu"<<jobs<<','<<step<<','<<r<<','<<frames<<','<<offsets[frames]<<','
           <<frames/step<<','<<us<<','<<check<<endl;
      }
    }
    cout<<step<<": "<<frames<<" states, "<<offsets[frames]<<" actions"<<endl;
  }
  log.close();
  return log&&dst?0:9;
}
