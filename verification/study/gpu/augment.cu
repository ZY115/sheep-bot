// Training augmentation only. A common height shift on a group of tall
// towers plus independent mistakes about coverage. Every known face, tray
// count, legal action and physical state transition stays unchanged.
extern "C" __global__ void transform(float* obs,const float* legal,const float* random){
  int i=threadIdx.x;
  __shared__ int ceiling;
  const int row=blockIdx.x*64+i;
  const float *u=random+blockIdx.x*64*10,*r=random+row*10;
  float* x=obs+row*80;
  if(i==0)ceiling=1;
  __syncthreads();
  // Keep some observations intact. The distribution never reaches validation.
  if(u[5]<.15f)return;
  float h=x[41]*20.f;
  bool ok=legal[row]>0;
  int next=1;
  if(ok){
    // A mistaken tower assignment affects many candidates at once.
    float scale=u[0]<.25f?.35f+1.20f*u[1]:.93f+.16f*u[1];
    float local=(r[7]+r[8]-1.f)*(u[2]<.45f?1.25f:3.5f);
    float stage=h>8?h*scale+local:h+.4f*local;
    if(h>12&&u[3]<.145f&&r[9]<.55f)stage=1+5*r[6];
    if(h<9&&u[3]>.86f&&r[9]<.38f)stage=9.f+14*r[6];
    next=max(1,min(39,int(stage+.5f)));
    atomicMax(&ceiling,next);
  }
  __syncthreads();
  if(!ok)return;
  const float actual=x[0]*160.f;
  float left=actual+36.f*(u[4]+u[6]-1.f);
  if(u[3]>.86f)left+=100.f*u[1];
  left=fmaxf(16*x[1]+16*x[11],left);
  x[0]=left/160.f;x[13]=left<60.f;
  if(x[2]<.75f)x[2]=.75f;
  x[12]=ceiling*.05f;x[40]=float(next)/ceiling;x[41]=next*.05f;
  x[42]=next==ceiling;x[43]=next==1;
  if(x[42])x[44]=1;
  if(r[0]<.14f)x[45]=next>=14?1.2f:next>4?.7f:next>1?.3f:0;
  int shown=int(x[65]),fresh=int(x[64]);
  int half=int(x[50]-x[51]),covered=int(x[51]);
  if(r[1]<.12f&&fresh>0)--fresh;
  else if(r[1]>.958f&&next>1)++fresh;
  if(r[2]<.24f&&covered>0)--covered;
  else if(r[2]>.906f&&next>1)++covered;
  int n=shown+fresh+half+covered;
  x[46]=n*.5f;x[47]=n==1;
  x[48]=fresh+shown;
  x[49]=(fresh+shown)*(next-1)*.05f;
  x[50]=covered+half;x[51]=covered;
  x[64]=fresh;x[68]=fresh+shown>0;x[69]=fresh+shown>1;
  x[74]=x[27]*x[40];x[75]=x[27]*fresh;
}
