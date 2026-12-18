#pragma once
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>

// Same-host payloads and tokens go through pinned shared host memory;
// network payloads use MSCCL++ GPUDirect RDMA channels.
class SharedLocal {
  void* mapping=nullptr;
  size_t bytes=0;
  uint64_t* expected=nullptr;
public:
  SharedLocal(std::shared_ptr<mscclpp::TcpBootstrap> bootstrap,int rank,size_t stride,int channels,std::vector<Link>& links) {
    int ids[8]={}; ids[rank]=getpid(); bootstrap->allGather(ids,sizeof(int));
    std::string name="/stragglar-multinode-"+std::to_string(ids[0])+"-"+std::to_string(rank/2);
    const size_t metadata=4096;
    bytes=metadata+4*stride;
    int fd=-1;
    if(rank%2==0) {
      fd=shm_open(name.c_str(),O_CREAT|O_EXCL|O_RDWR,0600);
      if(fd<0 || ftruncate(fd,bytes)) throw std::runtime_error("Cannot create local shared memory");
    }
    bootstrap->barrier();
    if(rank%2) fd=shm_open(name.c_str(),O_RDWR,0600);
    if(fd<0) throw std::runtime_error("Cannot open local shared memory");
    mapping=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);close(fd);
    if(mapping==MAP_FAILED) throw std::runtime_error("Cannot map local shared memory");
    if(cudaHostRegister(mapping,bytes,cudaHostRegisterPortable|cudaHostRegisterMapped)!=cudaSuccess)
      throw std::runtime_error("Cannot pin local shared memory");
    void* gpu=nullptr;
    if(cudaHostGetDevicePointer(&gpu,mapping,0)!=cudaSuccess) throw std::runtime_error("Cannot map host memory to GPU");
    const int count=channels*3+1;
    if(2*count*sizeof(uint64_t)>metadata) throw std::runtime_error("Too many local tokens");
    cudaMalloc(&expected,count*sizeof(uint64_t));cudaMemset(expected,0,count*sizeof(uint64_t));
    for(int c=0;c<count;++c) {
      auto& l=links[c*8+(rank^1)];l.local=2;l.strideBytes=stride;
      auto* tokens=static_cast<uint64_t*>(gpu);
      l.hostIn=tokens+(rank%2)*count+c;l.hostOut=tokens+(1-rank%2)*count+c;l.hostExpected=expected+c;
      l.hostScratchIn=static_cast<char*>(gpu)+metadata+(rank%2)*2*stride;
      l.hostScratchOut=static_cast<char*>(gpu)+metadata+(1-rank%2)*2*stride;
      l.hostInboxBase=(9+rank*2)*stride;
    }
    bootstrap->barrier();
    if(rank%2==0) shm_unlink(name.c_str());
  }
  ~SharedLocal() { if(expected) cudaFree(expected);if(mapping && mapping!=MAP_FAILED) {cudaHostUnregister(mapping);munmap(mapping,bytes);} }
};
