// 普通搜索继续用项目原有网络，未知发牌、无道具时才选另一套参数。
// 两套权重的结构相同，额外文件和原来的 net.bin 放在一起。
#pragma once
#include <filesystem>
#include "net.hpp"
#include "adaptive.hpp"

namespace sheep {
struct Networks {
  Net original, blind;
  bool load(const char* file) {
    const auto sibling = std::filesystem::path(file).parent_path() / "blind.bin";
    return original.load(file) && blind.load(sibling.c_str());
  }
  const Net* pick(const Budget& b) const {
    return b.blindMode && (b.adapt & RISK) ? &blind : &original;
  }
};
}  // namespace sheep
