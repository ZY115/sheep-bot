#pragma once
namespace sheep::variations {
inline int get(const char* key,int fallback){
  const auto s=std::getenv(key);
  return s?std::atoi(s):fallback;
}
inline const int guesses=get("STUDY_GUESSES",32),quota=get("STUDY_QUOTA",0);
inline const int cutoff=get("STUDY_CUTOFF",60),draws=get("STUDY_DRAWS",0),
                 nodes=get("STUDY_NODES",128),top=get("STUDY_TOP",5),threshold=get("STUDY_THRESHOLD",115);
inline const bool review=get("STUDY_REVIEW",1),probe=get("STUDY_PROBE",1),
                  paired=get("STUDY_PAIRED",1),rollout=get("STUDY_ROLLOUT",0);
inline const double ruled=get("STUDY_RULED",66)/100.,
                    survival=get("STUDY_SURVIVAL",70)/100.,
                    victory=(100-get("STUDY_SURVIVAL",70))/100.;
inline const double explore=get("STUDY_EXPLORE",50)/100.,
                    prior=get("STUDY_PRIOR",30)/100., inner=get("STUDY_INNER",30)/100.;
inline void configure(Budget& b){
  b.explore=explore;b.lin=prior;b.own=inner;
}
}
