static void save(Net& net, const char* file) { FILE* f = fopen(file, "wb"); if (!f) { perror(file); exit(1); } fwrite(&Net::TAG, 4, 1, f); fwrite(net.raw(), 4, Net::SIZE, f); fclose(f); }

// 把输出的误差 dy 往回传，累加到梯度 g；da 是对“各行之和”的梯度，由调用者加到用到的各行上
static void back(const Net& net, const Net::Trace& t, const float* dy, Net& g, float* da) {
  float dk[Net::K] = {}, dh[Net::H] = {}; std::memset(da, 0, sizeof(float) * Net::D);
  for (int o = 0; o < Net::OUT; o++) if (dy[o] != 0) { g.b3[o] += dy[o]; for (int j = 0; j < Net::K; j++) { g.w3[o][j] += dy[o] * t.k[j]; dk[j] += dy[o] * net.w3[o][j]; } }
  for (int j = 0; j < Net::K; j++) { if (t.k[j] <= 0) dk[j] = 0; g.b2[j] += dk[j]; }
  for (int e = 0; e < Net::H; e++) { float s = 0; for (int j = 0; j < Net::K; j++) s += dk[j] * net.w2[e][j]; if (t.h[e] > 0) { dh[e] = s; for (int j = 0; j < Net::K; j++) g.w2[e][j] += dk[j] * t.h[e]; } }
  for (int j = 0; j < Net::H; j++) g.b1[j] += dh[j];
  for (int e = 0; e < Net::D; e++) if (t.a[e] > 0) { float s = 0; for (int j = 0; j < Net::H; j++) { s += dh[j] * net.w1[e][j]; g.w1[e][j] += dh[j] * t.a[e]; } da[e] = s; }
  for (int e = 0; e < Net::D; e++) g.b0[e] += da[e];
  da[Net::D - 1] += dy[3];
}

struct Adam {
  std::vector<float> m, v; uint64_t round = 0;
  Adam() : m(Net::SIZE, 0), v(Net::SIZE, 0) {}
  void step(Net& net, std::vector<std::unique_ptr<Net>>& grad, float lr) {
    round++; const float b1 = 0.9f, b2 = 0.999f, c1 = 1 - std::pow(b1, float(std::min<uint64_t>(round, 5000))), c2 = 1 - std::pow(b2, float(std::min<uint64_t>(round, 20000))); float* w = net.raw();
    for (size_t k = 0; k < Net::SIZE; k++) { float g = 0; for (auto& one : grad) g += one->raw()[k]; m[k] = b1 * m[k] + (1 - b1) * g; v[k] = b2 * v[k] + (1 - b2) * g * g; w[k] -= lr * (m[k] / c1) / (std::sqrt(v[k] / c2) + 1e-8f); }
  }
};

