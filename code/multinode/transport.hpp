#pragma once
#include <mscclpp/port_channel.hpp>
#include <filesystem>
#include <array>
#include "local_staging.hpp"

// Full host mesh: NIC 0 joins 0-1 and 2-3; NIC 1 joins 0-3 and 1-2;
// NIC 2 joins 0-2 and 1-3.
// One persistent proxy per peer.
class MultinodeTransport {
  mscclpp::Communicator comm;
  std::array<std::unique_ptr<mscclpp::ProxyService>,8> proxies;
  std::array<mscclpp::Connection,8> conns;
  std::array<std::vector<mscclpp::RegisteredMemory>,3> memories;
  std::unique_ptr<SharedLocal> localStaging;
public:
  std::vector<Link> links;
  MultinodeTransport(std::shared_ptr<mscclpp::TcpBootstrap> bootstrap,void* data,size_t stride,
               int rank,int gpu,int channels):comm(bootstrap),links(channels*24+8) {
    const int nics[4][4]={{-1,0,2,1},{0,-1,1,2},{2,1,-1,0},{1,2,0,-1}};
    const char* netdevs[]={"enp13s0f0np0","enp13s0f1np1","enp160s0f0np0"};
    std::array<mscclpp::Transport,3> transports;
    for(int n=0;n<3;++n) {
      std::string name;
      for(auto& path:std::filesystem::directory_iterator("/sys/class/infiniband"))
        if(std::filesystem::exists(path.path()/"device/net"/netdevs[n])) name=path.path().filename();
      if(name.empty()) throw std::runtime_error("Missing HCA for netdev");
      transports[n]=mscclpp::getIBTransportByDeviceName(name);
    }
    std::array<std::shared_future<mscclpp::Connection>,8> pending;
    std::array<std::vector<std::shared_future<mscclpp::RegisteredMemory>>,8> remote;
    std::array<std::vector<std::shared_future<mscclpp::Semaphore>>,8> sems;
    for(int p=0;p<8;++p) if(p/2!=rank/2) {
      int n=nics[rank/2][p/2];
      pending[p]=comm.connect({transports[n],{mscclpp::DeviceType::GPU,gpu}},p,0);
      std::cerr<<"BIND rank="<<rank<<" peer="<<p<<" nic="<<n<<" transport="<<"MSCCL++-RDMA"<<"\n";
    }

    for(int n=0;n<3;++n) for(int u=0;u<25;++u)
      memories[n].push_back(comm.registerMemory(static_cast<char*>(data)+u*stride,stride,transports[n]));
    for(int p=0;p<8;++p) if(p/2!=rank/2) {
      int n=nics[rank/2][p/2];
      conns[p]=pending[p].get();
      for(int u=0;u<25;++u) {
        comm.sendMemory(memories[n][u],p,100+u);
        remote[p].push_back(comm.recvMemory(p,100+u));
      }
      for(int c=0;c<channels*3+1;++c) sems[p].push_back(comm.buildSemaphore(conns[p],p,200+c));
    }
    for(int p=0;p<8;++p) if(p/2!=rank/2) {
      int n=nics[rank/2][p/2];
      auto& proxy=proxies[p]; proxy=std::make_unique<mscclpp::ProxyService>();
      for(int u=0;u<25;++u) {
        auto id=proxy->addMemory(remote[p][u].get());
        if(id!=unsigned(u)) throw std::runtime_error("Unexpected remote memory ID");
      }
      for(int u=0;u<25;++u) {
        auto id=proxy->addMemory(memories[n][u]);
        if(id!=unsigned(25+u)) throw std::runtime_error("Unexpected local memory ID");
      }
      for(int c=0;c<channels*3+1;++c) {
        auto sem=sems[p][c].get();
        auto id=proxy->addSemaphore(sem);
        auto& link=links[c*8+p];
        link.local=0; link.strideBytes=stride; link.dstBase=0; link.srcBase=25;
        link.port=proxy->portChannel(id,0,25).deviceHandle();
      }
    }
    localStaging=std::make_unique<SharedLocal>(bootstrap,rank,stride,channels,links);
    for(int c=0;c<channels*3+1;++c) links[c*8+(rank^1)].hostSource=static_cast<float*>(data);
    std::cerr<<"LOCAL_TRANSPORT rank="<<rank<<" pinned-shared-host-memory\n";
    bootstrap->barrier();
  }
  void start() { for(auto& p:proxies) if(p) p->startProxy(); }
  void stop() { for(auto& p:proxies) if(p) p->stopProxy(); }
};
