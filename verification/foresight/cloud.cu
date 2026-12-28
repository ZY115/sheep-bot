// One block per action, a matched random stream per thread. Graph assembly
// uses no group, seed or hidden labels from the simulation dataset.
using namespace cloud;
extern "C" __global__ void compare(const short* states,const int* arms,int* out){
    const int site=blockIdx.x,j=threadIdx.x;
    __shared__ Board g;
    __shared__ int valid,summary[64];
    if(j==0)valid=g.load(states+Batch*arms[2*site]);
    if(j<64)summary[j]=0;
    __syncthreads();
    const int regime=j&1;
    Path trial(g,j>>1,regime);
    Trace result;
    bool ok=valid&&trial.run(arms[2*site+1],(j>>1)&1,result);
    if(!ok)atomicAdd(summary+63,-10000);
    if(ok){
        for(int i=0;i<32;i++){
            int t=result.metric(i);
            if(t)atomicAdd(summary+32*regime+i,t);
        }
    }
    __syncthreads();
    if(j<64)out[64*site+j]=summary[j];
}
