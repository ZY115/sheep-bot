#include "frontier.hpp"
#include <cstdio>
#include <cstdlib>
int main(int argc,char** argv){
    if(argc!=3)return 1;
    FILE* in=std::fopen(argv[1],"rb");
    FILE* out=std::fopen(argv[2],"wb");
    if(!in||!out)return 2;
    int16_t head[4],a[512];float row[joint::D+4];
    int n=0;
    while(std::fread(head,sizeof(head),1,in)){
        int len=head[0];
        if(len<=0||len>512||int(std::fread(a,2,len,in))!=len)return 3;
        joint::Graph g;joint::State s;
        if(!g.load(a,len,s))return 4;
        g.features(s,row);
        row[128]=head[1];row[129]=head[2];row[130]=head[3];row[131]=s.stock;
        if(!std::fwrite(row,sizeof(row),1,out))return 5;
        ++n;
    }
    std::fclose(in);std::fclose(out);std::printf("feature rows %d\n",n);
}
