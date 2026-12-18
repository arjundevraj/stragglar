#pragma once
#include "../lazy/schedules.h"

// RHD with the single-node partners and unit ownership, one unit per transfer.
static Algo distributed_rhd() {
  Algo a=build_rhd();
  for(int r=0;r<NR;++r) {
    HProg expanded;
    for(const auto& step:a.prog[r]) {
      const int units=step.front().nUnits;
      for(const auto& op:step) if(op.nUnits!=units) throw std::runtime_error("RHD unit-count mismatch");
      for(int u=0;u<units;++u) {
        HStep part;
        for(auto op:step) {
          if(op.in>=0) op.in+=u;
          if(op.out>=0) op.out+=u;
          op.nUnits=1;part.push_back(op);
        }
        expanded.push_back(part);
      }
    }
    a.prog[r]=std::move(expanded);
  }
  return a;
}

// Broadcast baseline (direct): 7-rank AllReduce, 0<->7 exchange-reduce, then a two-root binomial broadcast
// over seven units.
static Algo distributed_broadcast() {
  Algo a=build_direct();a.nUnits=7;
  for(int r=0;r<NR;++r) {
    HProg expanded;
    for(const auto& step:a.prog[r]) for(int u=0;u<7;++u) {
      HStep part;
      for(auto op:step) {
        if(op.in>=0) op.in=u;
        if(op.out>=0) op.out=u;
        part.push_back(op);
      }
      expanded.push_back(part);
    }
    a.prog[r]=std::move(expanded);
  }
  prepend_prework_rs(a);
  for(int r=0;r<7;++r) {
    const int next=(r+1)%7,previous=(r+6)%7;
    HProg gather;
    gather.push_back({Snd(next,r)});
    for(int k=1;k<6;++k) {
      HOp op=Rcv(previous,md(r-k,7));op.send={next};
      gather.push_back({op});
    }
    gather.push_back({Rcv(previous,md(r-6,7))});
    a.prog[r].insert(a.prog[r].begin()+a.nPre[r],gather.begin(),gather.end());
    a.nPre[r]+=gather.size();
  }
  return a;
}

static Algo distributed_schedule(const std::string& name) {
  if(name=="rhd") return distributed_rhd();
  if(name=="direct") return distributed_broadcast();
  if(name=="ring") return build_ring();
  if(name=="stragglar") {auto a=build_stragglar();prepend_prework_rs(a);return a;}
  throw std::runtime_error("Unknown distributed schedule: "+name);
}
