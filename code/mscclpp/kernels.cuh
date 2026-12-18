#pragma once
#ifndef AR_NR
#define AR_NR 8
#endif
#include <cuda_runtime.h>
#include <mscclpp/memory_channel_device.hpp>
#include <mscclpp/port_channel_device.hpp>

// Independent ready/credit semaphores per peer and CTA; two receive slots.
struct Link
{
  int local;
  size_t strideBytes;
#ifdef AR_MULTINODE
  unsigned dstBase, srcBase;
  uint64_t *hostIn, *hostOut, *hostExpected;
  char *hostScratchIn, *hostScratchOut;
  size_t hostInboxBase;
  const float* hostSource;
  __device__ uint64_t hostLoad(uint64_t* p) {
    uint64_t v; asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(v):"l"(p):"memory"); return v;
  }
  __device__ void hostSignal() {
    uint64_t v=hostLoad(hostOut)+1;
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(hostOut),"l"(v):"memory");
  }
#endif
  mscclpp::MemoryChannelDeviceHandle memory;
  mscclpp::PortChannelDeviceHandle port;
  __device__ void signal()
  {
#ifdef AR_MULTINODE
    if(local==2) { hostSignal(); return; }
#endif
    if (local)
      memory.signal();
    else
      port.signal();
  }
  __device__ void wait()
  {
#ifdef AR_MULTINODE
    if(local==2) { uint64_t target=++*hostExpected; while(hostLoad(hostIn)<target) {} return; }
#endif
    if (local)
      memory.wait(-1);
    else
      port.wait(-1);
  }
  __device__ bool poll() {
#ifdef AR_MULTINODE
    if(local==2) { if(hostLoad(hostIn)>*hostExpected) { ++*hostExpected; return true; } return false; }
#endif
    return local ? memory.poll() : port.poll();
  }
  __device__ void put(size_t dst, size_t src, size_t bytes)
  {
#ifdef AR_MULTINODE
    if(local==2) {
      auto* target=reinterpret_cast<volatile float*>(hostScratchOut+dst-hostInboxBase);
      auto* source=hostSource;
      for(size_t i=threadIdx.x;i<bytes/sizeof(float);i+=blockDim.x) target[i]=source[src/sizeof(float)+i];
      __threadfence_system(); __syncthreads();
      if(threadIdx.x==0) hostSignal();
      __syncthreads(); return;
    }
#endif
    if (local)
    {
      memory.put(dst, src, bytes, threadIdx.x, blockDim.x);
      __syncthreads();
      if (threadIdx.x == 0)
        memory.signal();
    }
    else if (threadIdx.x == 0)
    {
      // Flush before the source buffer is reused.
      if (bytes)
        static_cast<mscclpp::BasePortChannelDeviceHandle &>(port).putWithSignalAndFlush(
#ifdef AR_MULTINODE
            dstBase + dst / strideBytes, dst % strideBytes, srcBase + src / strideBytes, src % strideBytes, bytes, -1);
#else
            dst / strideBytes, dst % strideBytes, src / strideBytes, src % strideBytes, bytes, -1);
#endif
      else
        port.signal();
    }
    __syncthreads();
  }
};
struct Operation
{
  int recv, send, in, out, sendPre;
};
struct Program
{
  int steps, opCount, pre;
  int begin[40], end[40];
  Operation ops[160];
};

__global__ void rendezvous(Link *links, int rank, int finish)
{
  if (threadIdx.x)
    return;
  if (!finish)
  {
    for (int p = 0; p < AR_NR; ++p)
      if (p != rank)
        links[p].signal();
    for (int p = 0; p < AR_NR; ++p)
      if (p != rank)
        links[p].wait();
  }
  else if (rank != AR_NR-1)
    links[AR_NR-1].signal();
  else
    for (int p = 0; p < AR_NR-1; ++p)
      links[p].wait();
}
__global__ void delay_kernel(unsigned long long ns)
{
  unsigned long long start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do
  {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < ns);
}

// Each early rank publishes one marker per CTA after its prework. Sample
// without waiting at rank 7's arrival; drain unobserved markers after timing.
__global__ void sample_entry(Link* links, int channels, int* observed, bool drain)
{
  if (threadIdx.x || blockIdx.x) return;
  int entered = 0;
  for (int p=0;p<AR_NR-1;++p) {
    bool all = true;
    for (int c=0;c<channels;++c) {
      int i=c*(AR_NR-1)+p;
      if (drain) { if (!observed[i]) links[c*8+p].wait(); }
      else observed[i]=links[c*8+p].poll();
      all = all && observed[i];
    }
    entered += all;
  }
  if (!drain) observed[channels*(AR_NR-1)]=entered;
}
__global__ void initialize(float *data, size_t stride, size_t unit, size_t count, int units, int rank, int seed)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(units) * unit; i += size_t(gridDim.x) * blockDim.x)
    data[(i / unit) * stride + i % unit] = i < count ? float(rank + 1) + float((i + seed) % 17) * 0.125f : 0.f;
}
__global__ void verify(const float *data, size_t stride, size_t unit, size_t count, int units, int seed, unsigned long long *bad)
{
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(units) * unit; i += size_t(gridDim.x) * blockDim.x)
  {
    float expected = i < count ? float(AR_NR*(AR_NR+1)/2) + float(AR_NR)*0.125f*float((i + seed) % 17) : 0.f;
    if (data[(i / unit) * stride + i % unit] != expected)
      atomicAdd(bad, 1ULL);
  }
}

__device__ void send_unit(Link *ready, Link *credit, float *data, size_t stride, size_t offset, size_t len,
                          int rank, int peer, size_t src, int *sent)
{
  int seq = sent[peer];
  if (seq >= 2 && threadIdx.x == 0)
    credit[peer].wait();
  __syncthreads();
  // data [0..7], forwarding scratch [8], inbox [9..24].
  size_t dst = (9 + rank * 2 + (seq % 2)) * stride + offset;
  ready[peer].put(dst * sizeof(float), src * sizeof(float), len * sizeof(float));
  sent[peer]++;
}
__global__ void execute(float *data, size_t stride, size_t unit, Program program, Link *channels, int rank,
                        int firstStep, int lastStep, Link* entryLinks = nullptr, size_t sliceElements = 0)
{
  Link *ready = channels + blockIdx.x * 16;
  Link *credit = ready + 8;
  const size_t channelBegin = (unit * blockIdx.x / gridDim.x / 4) * 4;
  const size_t channelEnd = blockIdx.x + 1 == gridDim.x ? unit : (unit * (blockIdx.x + 1) / gridDim.x / 4) * 4;
  const size_t channelLength = channelEnd-channelBegin;
  const size_t pieceSize = sliceElements ? sliceElements : (channelLength ? channelLength : 1);
  // Run each small piece's whole dependency chain before the next,
  // and finish all pre-work pieces before publishing the entry marker.
  const int phases = sliceElements && firstStep < program.pre && program.pre < lastStep ? 2 : 1;
  int sent[8] = {}, received[8] = {};
  for(int phase=0;phase<phases;++phase) {
    int beginStep = phase ? program.pre : firstStep;
    int endStep = phases==2 && phase==0 ? program.pre : lastStep;
    if(entryLinks && rank!=AR_NR-1 && beginStep==program.pre && threadIdx.x==0)
      entryLinks[blockIdx.x*8+AR_NR-1].signal();
    // Empty channel partitions still exchange zero-byte ready/credit messages.
    size_t pieces = channelLength ? (channelLength+pieceSize-1)/pieceSize : 1;
    for(size_t piece=0;piece<pieces;++piece) {
      size_t offset=channelBegin+piece*pieceSize;
      size_t len=channelLength ? (channelEnd-offset < pieceSize ? channelEnd-offset : pieceSize) : 0;
      for(int step=beginStep;step<endStep;++step) {
        if(!sliceElements && entryLinks && rank!=AR_NR-1 && step==program.pre && step!=beginStep && threadIdx.x==0)
          entryLinks[blockIdx.x*8+AR_NR-1].signal();
    // Publish independent sends before waiting for any receives in this step.
    for (int k = program.begin[step]; k < program.end[step]; ++k)
    {
      Operation op = program.ops[k];
      if (op.send >= 0 && (op.recv < 0 || op.sendPre))
        send_unit(ready, credit, data, stride, offset, len, rank, op.send, op.in * stride + offset, sent);
    }
    for (int k = program.begin[step]; k < program.end[step]; ++k)
    {
      Operation op = program.ops[k];
      if (op.recv < 0)
        continue;
      if (threadIdx.x == 0)
        ready[op.recv].wait();
      __syncthreads();
      size_t src = (9 + op.recv * 2 + (received[op.recv] % 2)) * stride + offset;
      size_t dst = (op.out >= 0 ? op.out : 8) * stride + offset;
      for (size_t i = threadIdx.x; i < len; i += blockDim.x) {
#ifdef AR_MULTINODE
        float incoming=ready[op.recv].local==2 ?
          reinterpret_cast<volatile float*>(ready[op.recv].hostScratchIn)[src-(9+op.recv*2)*stride+i] : data[src+i];
#else
        float incoming=data[src+i];
#endif
        data[dst + i] = incoming + (op.in >= 0 ? data[op.in * stride + offset + i] : 0.f);
      }
      __syncthreads();
      if (threadIdx.x == 0)
        credit[op.recv].signal();
      received[op.recv]++;
      if (op.send >= 0 && !op.sendPre)
        send_unit(ready, credit, data, stride, offset, len, rank, op.send, dst, sent);
    }
      }
    }
  }
  // Consume every remaining credit before the next invocation.
  for (int p = 0; p < AR_NR; ++p)
    if (p != rank && threadIdx.x == 0)
      for (int j = 0; j < (sent[p] < 2 ? sent[p] : 2); ++j)
        credit[p].wait();
}

// Checks the tail elements that the unit schedule does not cover.
__global__ void verify_tail_debug(const float* tail,size_t count,int rank,int seed,bool complete,unsigned long long* bad) {
  for(size_t i=threadIdx.x;i<count;i+=blockDim.x) {
    float expected=complete?float(AR_NR*(AR_NR+1)/2)+float(AR_NR)*.125f*float((i+seed)%17):float(rank+1)+float((i+seed)%17)*.125f;
    if(tail[i]!=expected) atomicAdd(bad,1ULL);
  }
}
