// Training simulator tests. Feed physical replays only to this offline executable.
#include "judge.hpp"
#include "continuation.hpp"
#include <iostream>
#include <sstream>

using namespace practice_f;
int main(int argc,char** argv){
    try{
        check(argc==2,"mode");
        std::string mode=argv[1];int n,mask,salt,kind;
        Continue actor;
        if(mode=="play")actor.load();
        while(std::cin>>n>>mask>>salt>>kind){
            std::stringstream text;
            for(int j=0;j<4*n;j++){int v;std::cin>>v;text<<v<<' ';}
            Scene d(text,salt);World w(d,mask);
            check(n==d.n,"deck length");
            while(w.left()){
                Seen s;Mapping map;w.observe(s,map);
                if(kind==0){
                    std::vector<int16_t> state;s.encode(state);
                    std::cout<<state.size();
                    for(int t:state)std::cout<<' '<<t;
                    for(int j=0;j<s.past;j++)std::cout<<' '<<s.history[j].z;
                    std::cout<<'\n'<<std::flush;
                    int a;check(bool(std::cin>>a),"no step");
                    if(a==Fail)break;
                    if(a==S){
                        int perm[Max];for(int i=0;i<n-w.past;i++)std::cin>>perm[i];w.use(S,perm);
                    }else w.play(a,map);
                }else{
                    int act=actor.rank(s).begin;
                    if(act==Fail)break;
                    w.play(act,map);
                }
                w.audit();check(w.steps<=d.n+12,"failed to progress");
            }
            std::cout<<"end "<<w.left()<<' '<<w.steps<<' '<<w.stock<<'\n'<<std::flush;
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
}
