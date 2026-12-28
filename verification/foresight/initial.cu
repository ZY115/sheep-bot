// Rebuild only the initial public observation at a chosen recognition threshold.
// The simulator has the original geometry. The policy receives only the projection.
namespace course {
extern "C" __global__ void opening(const Deck* decks,Frame* frames){
    int b=blockIdx.x,i=threadIdx.x;
    const Deck& d=decks[b];Frame& f=frames[b];
    __shared__ unsigned bits;
    if(i==0)bits=0;
    if(i<Words)f.known[i]=f.lit[i]=0;
    __syncthreads();
    uncover(d,f,-1,true);
    __syncthreads();
    if(i<d.total&&has(f.known,i))atomicOr(&bits,1u<<face(d.cell[i]));
    __syncthreads();
    if(i==0)f.kinds=bigger(15,__popc(bits));
}
} // namespace course
