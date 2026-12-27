#pragma once
#include "flow.hpp"
namespace lane {
struct PolicyInput {
  lane::Flow flow;
  lane::Player model;
  lane::Height estimator;
  int restore=0,quick=600;bool relaxed=true;
  float gain=1;
  double temperature=1.30;
  void load(){
    auto file=std::getenv("STUDY_AGENT");
    if(!file||!model.load(file))throw std::runtime_error("actor");
    if(auto h=std::getenv("STUDY_HEIGHT")){
      if(!estimator.load(h))throw std::runtime_error("height");
      restore=std::getenv("STUDY_RESTORE")?std::stoi(std::getenv("STUDY_RESTORE")):2;
    }
    if(auto n=std::getenv("STUDY_TEMP"))temperature=std::stoi(n)*.01;
    if(auto n=std::getenv("STUDY_GAIN"))gain=std::stoi(n)*.01f;
    if(temperature<=0||gain<0||gain>1||restore<0||restore>3)throw std::runtime_error("policy settings");
    flow.configure();
  }
};
} // namespace lane
