// 只筛选米色边框的位置。与 vision.rings 的 OpenCV 参考实现同阈值、同行序。
// 传入 uint8 米色掩码的 int32 积分图，不持有 Python 内存。负返回值交给参考实现。
#include <cstdint>
#include <algorithm>
using I = int32_t;
extern "C" int sheep_edges_v1(const I* data, int rows, int cols, int w, int h,
                             int top, int bottom, int a, int b, int c, int d,
                             I* out, int cap) {
  if (!data || !out || rows < 2 || cols < 2 || rows > 32768 || cols > 32768 ||
      w < 8 || h < 8 || w >= cols || h >= rows || a < 0 || b <= 0 || c < 0 ||
      d <= 0 || a > h || b > h-a || c > w || d > w-c || cap < 1 || cap > 1048576 ||
      top < 4 || bottom > rows-1-h-4) return -1;
  const int lim=cols-1-w-4, threshold=(6*b+2)/5, outer=9*b/10;
  int n=0;
  for (int y=top; y<bottom; ++y) {
    const I* u=data+(y+a)*cols;
    const I* v=u+b*cols;
    const I* low=data+(y+h-3)*cols+c;
    const I* edge=low+4*cols;
    auto side=[&](int k) {return v[k+2]-u[k+2]-v[k]+u[k];};
    auto base=[&](const I* p) {return p[2*cols+d]-p[2*cols]-p[d]+p[0];};
    for (int x=4; x<lim; ++x) {
      if (side(x+1)<threshold || side(x-3)>outer) continue;
      if (5*side(x+w-3)<6*b || side(x+w+1)>outer) continue;
      if (5*base(low+x)<6*d || 10*base(edge+x)>9*d) continue;
      if (n==cap) return -1;
      out[2*n]=x;out[2*n+1]=y;
      ++n;
    }
  }
  return n;
}

