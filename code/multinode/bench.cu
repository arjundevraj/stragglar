// Eight-rank multi-node benchmark: native MSCCL++ verbs and pinned shared-memory local exchanges.
#include <mscclpp/core.hpp>
#include <mscclpp/memory_channel.hpp>
#include <mscclpp/port_channel.hpp>
#include <mscclpp/utils.hpp>

#include <algorithm>
#include <cmath>
#include <unistd.h>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <stdexcept>
#ifndef AR_NR
#define AR_NR 8
#endif
#include "../mscclpp/schedules.hpp"
#include "../mscclpp/kernels.cuh"
#include "transport.hpp"
#define CUDA(call)                                     \
  do                                                   \
  {                                                    \
    auto e = (call);                                   \
    if (e != cudaSuccess)                              \
      throw std::runtime_error(cudaGetErrorString(e)); \
  } while (0)
static std::vector<std::string> split(const std::string &s)
{
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string x;
  while (std::getline(ss, x, ','))
    out.push_back(x);
  return out;
}
static int envint(const char *key)
{
  const char *x = getenv(key);
  if (!x)
    throw std::runtime_error(std::string("Missing ") + key);
  return std::stoi(x);
}
// AllPairs, with multicast and multi-source reduction expanded into single-peer operations.
static Algo multinode_schedule(const std::string& name) {
  if(name!="allpairs") return distributed_schedule(name);
  Algo a=build_allpairs();
  for(int r=0;r<8;++r) {
    HStep rs,ag;
    for(int p=0;p<8;++p) if(p!=r) rs.push_back(Snd(p,p));

    for(int p=0;p<8;++p) if(p!=r) ag.push_back(Snd(p,r));
    for(int p=0;p<8;++p) if(p!=r) ag.push_back(Rcv(p,p));
    a.prog[r]={rs};
    for(int p=0;p<8;++p) if(p!=r) a.prog[r].push_back({RcvRed(p,r)});
    a.prog[r].push_back(ag);
  }
  return a;
}

static Program program_for(const std::string &name, int rank)
{
  Algo a = multinode_schedule(name);
  auto error = validate(a, false);
  if (!error.empty())
    throw std::runtime_error(error);
  Program p{};
  p.steps = a.prog[rank].size();
  p.pre = a.nPre[rank];
  if (p.steps > 40)
    throw std::runtime_error("Too many steps");
  for (int s = 0; s < p.steps; ++s)
  {
    p.begin[s] = p.opCount;
    for (const auto &o : a.prog[rank][s])
    {
      if (o.recv.size() > 1 || o.send.size() > 1 || o.nUnits != 1 || p.opCount >= 160)
        throw std::runtime_error("Unsupported schedule operation");
      p.ops[p.opCount++] = {o.recv.empty() ? -1 : o.recv[0], o.send.empty() ? -1 : o.send[0], o.in, o.out, o.sendPre};
    }
    p.end[s] = p.opCount;
  }
  return p;
}

__global__ void pair_probe(Link* links,int peer) { links[peer].signal(); links[peer].wait(); }

int main(int argc, char **argv)
try
{
  if(argc==2 && std::string(argv[1])=="--check-schedules") {
    for(auto name:{"stragglar","ring","rhd","direct","allpairs"}) for(int rank=0;rank<AR_NR;++rank) {
      auto p=program_for(name,rank);
      std::cout<<name<<" rank="<<rank<<" steps="<<p.steps<<" pre="<<p.pre<<" ops="<<p.opCount<<"\n";
    }
    return 0;
  }
  std::map<std::string, std::string> args{{"--algs", "stragglar,ring,rhd,direct,allpairs"}, {"--sizes", "1048576"}, {"--iters", "10"}, {"--warmup", "2"}, {"--delay", "0"}, {"--channels", "4"}, {"--out", "mscclpp.csv"}, {"--tail-modes", "padded"}, {"--prework", "custom"}, {"--slice-bytes", "0"}, {"--slice-algs", "all"}, {"--ideal-delays", ""}};
  for (int i = 1; i < argc; i += 2)
  {
    if (i + 1 == argc || !args.count(argv[i]))
      throw std::runtime_error("Unknown/missing argument: " + std::string(argv[i]));
    args[argv[i]] = argv[i + 1];
  }
  int rank = envint("SLURM_PROCID"), local = envint("SLURM_LOCALID");
  int nodes = envint("SLURM_JOB_NUM_NODES");
  int ranksPerNode = 2;
  if (envint("SLURM_NTASKS") != 8 || nodes != 4 || rank < 0 || rank >= 8 ||
      rank / 2 != envint("SLURM_NODEID") || local != rank % 2)
    throw std::runtime_error("Requires four hosts with two ranks each");
  int devices = 0;
  CUDA(cudaGetDeviceCount(&devices));
  CUDA(cudaSetDevice(devices == 1 ? 0 : local));
  int channels = std::stoi(args["--channels"]), iters = std::stoi(args["--iters"]), warmup = std::stoi(args["--warmup"]);
  // 24*C+8 semaphore slots must fit MSCCL++'s 10-bit semaphore identifier.
  if (channels < 1 || channels > 32 || iters < 1 || warmup < 0)
    throw std::runtime_error("Invalid iteration/channel count");
  size_t sliceBytes=std::stoull(args["--slice-bytes"]);
  if(sliceBytes && (sliceBytes<4096 || sliceBytes>64*1024*1024 || sliceBytes%16))
    throw std::runtime_error("slice-bytes: 0 or 4096..67108864, multiple of 16");
  if(args["--slice-algs"]!="all" && args["--slice-algs"]!="stragglar")
    throw std::runtime_error("slice-algs: all or stragglar");
  auto algorithmSliceBytes=[&](const std::string& name) {
    return args["--slice-algs"]=="all" || name=="stragglar" ? sliceBytes : size_t(0);
  };
  if(args["--prework"]!="custom" || args["--tail-modes"]!="padded")
    throw std::runtime_error("Only --prework custom and --tail-modes padded are supported");
  auto preworkBackend=[](const std::string&) { return "custom"; };
  auto algs = split(args["--algs"]);
  for (auto a:algs)
    if(a!="stragglar" && a!="ring" && a!="rhd" && a!="direct" && a!="allpairs")
      throw std::runtime_error("Supported algorithms: stragglar,ring,rhd,direct,allpairs");
  std::vector<std::string> tailModes{"padded"};
  double idealMarginMs=getenv("AR_IDEAL_MARGIN_MS")?std::stod(getenv("AR_IDEAL_MARGIN_MS")):0.2;
  if(!std::isfinite(idealMarginMs) || idealMarginMs<0 || idealMarginMs>60000)
    throw std::runtime_error("Invalid ideal calibration margin");
  bool ideal = args["--delay"] == "ideal";
  bool postPrework = args["--delay"] == "post-prework"; // diagnostic: rank 7 starts once the prework has finished
  double delay = (ideal || postPrework) ? 0 : std::stod(args["--delay"]);
  if (!std::isfinite(delay) || delay < 0 || delay > 60000)
    throw std::runtime_error("Delay must be 0..60000 ms, ideal, or post-prework");
  std::vector<size_t> sizes;
  size_t maxBytes = 0;
  for (auto s : split(args["--sizes"]))
  {
    size_t n = std::stoull(s);
    if (n < 4 || n % 4 || n > (size_t(4) << 30))
      throw std::runtime_error("FP32 sizes must be multiples of 4, up to 4 GiB");
    sizes.push_back(n);
    maxBytes = std::max(n, maxBytes);
  }
  // Allocate enough for either early-rank LEAP chunks or world-size ring chunks, plus double-buffered inboxes.
  size_t stride = ((maxBytes / 4 + AR_NR-2) / (AR_NR-1) + 3) / 4 * 4;
  float *data;
  CUDA(cudaMalloc(&data, 25 * stride * sizeof(float)));
  unsigned long long *bad;
  CUDA(cudaMalloc(&bad, sizeof(*bad)));
  cudaStream_t stream;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const char *address = getenv("MSCCLPP_BOOTSTRAP_ADDR");
  if (!address)
    throw std::runtime_error("Set MSCCLPP_BOOTSTRAP_ADDR=ip:port");
  auto bootstrap = std::make_shared<mscclpp::TcpBootstrap>(rank, AR_NR);
  bootstrap->initialize(std::string(address), 120);
  // Verify physical hosts before selecting local staging versus RDMA.
  char hosts[AR_NR][256] = {};
  gethostname(hosts[rank], 256);
  bootstrap->allGather(hosts, 256);
  unsigned remoteMask = 0;
  for (int p = 0; p < AR_NR; ++p) {
    bool sameHost = std::string(hosts[p]) == hosts[rank];
    if (sameHost != (p / ranksPerNode == rank / ranksPerNode))
      throw std::runtime_error("Unexpected host placement");
    if (!sameHost) remoteMask |= 1u << p;
  }
  std::cerr << "PLACEMENT rank=" << rank << " host=" << hosts[rank]
            << " local_rank=" << local << " remote_mask=" << remoteMask << "\n";
  MultinodeTransport proxy(bootstrap,data,stride*sizeof(float),rank,local,channels);
  auto& links=proxy.links;
  Link *gpuLinks;
  CUDA(cudaMalloc(&gpuLinks, links.size() * sizeof(Link)));
  CUDA(cudaMemcpy(gpuLinks, links.data(), links.size() * sizeof(Link), cudaMemcpyHostToDevice));
  proxy.start();
  for(int a=0;a<8;++a) for(int b=a+1;b<8;++b) {
    if(rank==a || rank==b) {
      std::cerr<<"PROBE_BEGIN rank="<<rank<<" peer="<<(rank==a?b:a)<<"\n";
      pair_probe<<<1,1,0,stream>>>(gpuLinks,rank==a?b:a);
      CUDA(cudaStreamSynchronize(stream));
      std::cerr<<"PROBE_PASS rank="<<rank<<" peer="<<(rank==a?b:a)<<"\n";
    }
    bootstrap->barrier();
  }

  float* tail; CUDA(cudaMalloc(&tail,28*sizeof(float)));
  auto runPrework=[&](const std::string& name,const Program& p,size_t unit) {
    if(p.pre) execute<<<channels,256,0,stream>>>(data,stride,unit,p,gpuLinks,rank,0,p.pre,nullptr,algorithmSliceBytes(name)/sizeof(float));
  };
  std::ofstream out;
  if (rank == (AR_NR-1))
  {
    out.open(args["--out"]);
    if (!out)
      throw std::runtime_error("Cannot open output");
    out << "algorithm,req_bytes,iter,exposed_ms,total_ms,delay_ms,channels,verified,tail_mode,tail_elements,debug_state_verified,actual_delay_ms,entered_at_arrival,ideal_delay_ms,timing_mode,prework_backend,slice_bytes\n";
    out.precision(9);
  }
  cudaEvent_t start, arrival, done;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&arrival));
  CUDA(cudaEventCreate(&done));
  int* observed;
  CUDA(cudaMalloc(&observed, (channels*(AR_NR-1)+1)*sizeof(int)));
  Link* entryLinks=gpuLinks+channels*16+8;
  std::map<size_t,double> idealDelays;
  if(!args["--ideal-delays"].empty()) {
    if(!ideal) throw std::runtime_error("--ideal-delays requires --delay ideal");
    auto values=split(args["--ideal-delays"]);
    if(values.size()!=sizes.size()) throw std::runtime_error("One calibrated delay required per size");
    for(size_t i=0;i<sizes.size();++i) {
      double value=std::stod(values[i]);
      if(!std::isfinite(value) || value<=0 || value>60000) throw std::runtime_error("Invalid calibrated delay");
      idealDelays[sizes[i]]=value;
      if(rank==7) std::cerr<<"REUSED_IDEAL_CALIBRATION bytes="<<sizes[i]<<" delay_ms="<<value<<"\n";
    }
  }
  if (ideal && idealDelays.empty()) {
    // Pre-work runs inside every timed iteration, concurrently with the straggler's sleep.
    for (size_t bytes:sizes) {
      double longest=0;
      size_t count=bytes/4, unit=((count+AR_NR-2)/(AR_NR-1)+3)/4*4;
      for (const auto& name: {std::string("stragglar"),std::string("direct")}) {
        auto p=program_for(name,rank);
        for (int rep=0;rep<4;++rep) {
          initialize<<<256,256,0,stream>>>(data,stride,unit,count,(AR_NR-1),rank,rep);
          CUDA(cudaStreamSynchronize(stream));
          bootstrap->barrier();
          rendezvous<<<1,1,0,stream>>>(gpuLinks+channels*16,rank,0);
          CUDA(cudaEventRecord(start,stream));
          runPrework(name,p,unit);
          CUDA(cudaEventRecord(done,stream));
          CUDA(cudaStreamSynchronize(stream));
          float times[AR_NR]={};
          CUDA(cudaEventElapsedTime(&times[rank],start,done));
          bootstrap->allGather(times,sizeof(float));
          if(rank==(AR_NR-1) && rep) std::cerr<<"PREWORK_SAMPLE backend="<<preworkBackend(name)<<" algorithm="<<name<<" bytes="<<bytes
            <<" channels="<<channels<<" rep="<<rep<<" max_ms="<<*std::max_element(times,times+(AR_NR-1))<<"\n";
          if (rep) for (int r=0;r<(AR_NR-1);++r) longest=std::max(longest,double(times[r]));
        }
      }
      idealDelays[bytes]=std::max(0.5,1.5*longest+idealMarginMs);
      if(rank==(AR_NR-1)) std::cerr<<"IDEAL_CALIBRATION bytes="<<bytes<<" prework_max_ms="<<longest
                          <<" delay_ms="<<idealDelays[bytes]<<"\n";
    }
  }
  for (const auto& tailMode:tailModes)
  for (auto name : algs)
    for (size_t bytes : sizes)
    {
      int units = (name == "stragglar" || name == "direct") ? (AR_NR-1) : AR_NR;
      size_t count = bytes / 4;
      size_t unit = ((count + units - 1) / units + 3) / 4 * 4;
      size_t tailCount=tailMode=="padded"?0:count%(4*(AR_NR-1));
      size_t headCount=count-tailCount;
      if(tailMode!="padded") unit=headCount/(AR_NR-1);
      bool complete=tailMode!="skip" || tailCount==0;
      double iterationDelay=ideal ? idealDelays.at(bytes) : delay;
      Program program{};
      program = program_for(name, rank);
      for (int iter = -warmup; iter < iters; ++iter)
      {
        int seed = iter + warmup;
        initialize<<<256, 256, 0, stream>>>(data, stride, unit, headCount, units, rank, seed);
        int tailSeed=seed+headCount%17;
        if(tailCount) initialize<<<1,32,0,stream>>>(tail,28,tailCount,tailCount,1,rank,tailSeed);
        if (postPrework && program.pre > 0)
          runPrework(name,program,unit);
        CUDA(cudaStreamSynchronize(stream));
        bootstrap->barrier();
        rendezvous<<<1, 1, 0, stream>>>(gpuLinks + channels * 16, rank, 0);
        CUDA(cudaEventRecord(start, stream));
        if (rank == (AR_NR-1) && iterationDelay > 0)
          delay_kernel<<<1, 1, 0, stream>>>(static_cast<unsigned long long>(iterationDelay * 1e6));
        CUDA(cudaEventRecord(arrival, stream));
        if (rank==(AR_NR-1)) sample_entry<<<1,1,0,stream>>>(entryLinks,channels,observed,false);
        execute<<<channels,256,0,stream>>>(data,stride,unit,program,gpuLinks,rank,postPrework ? program.pre : 0,program.steps,entryLinks,algorithmSliceBytes(name)/sizeof(float));
        rendezvous<<<1, 1, 0, stream>>>(gpuLinks + channels * 16, rank, 1);
        CUDA(cudaEventRecord(done, stream));
        if (rank==(AR_NR-1)) sample_entry<<<1,1,0,stream>>>(entryLinks,channels,observed,true);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(stream));
        float exposed, total;
        CUDA(cudaEventElapsedTime(&exposed, arrival, done));
        CUDA(cudaEventElapsedTime(&total, start, done));
        int entered=-1;
        if(rank==(AR_NR-1)) CUDA(cudaMemcpy(&entered,observed+channels*(AR_NR-1),sizeof(int),cudaMemcpyDeviceToHost));
        int invalidIdeal[AR_NR]={};
        if(rank==(AR_NR-1) && ideal && entered!=(AR_NR-1)) invalidIdeal[rank]=1;
        bootstrap->allGather(invalidIdeal,sizeof(int));
        for(int e:invalidIdeal) if(e) throw std::runtime_error("Ideal delay did not hide all early ranks' prework; increase calibration margin");
        CUDA(cudaMemsetAsync(bad, 0, sizeof(*bad), stream));
        verify<<<256, 256, 0, stream>>>(data, stride, unit, headCount, units, seed, bad);
        if(tailCount) verify_tail_debug<<<1,32,0,stream>>>(tail,tailCount,rank,tailSeed,complete,bad);
        unsigned long long errors[AR_NR] = {};
        CUDA(cudaMemcpyAsync(&errors[rank], bad, sizeof(*bad), cudaMemcpyDeviceToHost, stream));
        CUDA(cudaStreamSynchronize(stream));
        bootstrap->allGather(errors, sizeof(*bad));
        for (auto e : errors)
          if (e)
            throw std::runtime_error("Elementwise verification failed");
        if (rank == (AR_NR-1) && iter >= 0)
        {
          out << name << "," << bytes << "," << iter << "," << exposed << "," << total << "," << ((ideal || postPrework) ? -1 : delay) << "," << channels << "," << complete << "," << tailMode << "," << tailCount << ",1,"
              << total-exposed << "," << entered << "," << (ideal ? iterationDelay : 0) << ","
              << (ideal ? "calibrated-delay" : (postPrework ? "post-prework" : "fixed-delay")) << ","<<preworkBackend(name)<<","<<algorithmSliceBytes(name)<<"\n";
          out.flush();
        }
      }
      if (rank == (AR_NR-1))
        std::cerr << "VERIFIED_DEBUG_STATE tail_mode=" << tailMode << " complete=" << complete << " " << name << " bytes=" << bytes << " iterations=" << iters << "\n";
    }
  bootstrap->barrier();
  proxy.stop();
  CUDA(cudaEventDestroy(start));
  CUDA(cudaEventDestroy(arrival));
  CUDA(cudaEventDestroy(done));
  CUDA(cudaStreamDestroy(stream));
  CUDA(cudaFree(gpuLinks));
  CUDA(cudaFree(bad));
  CUDA(cudaFree(observed));
  CUDA(cudaFree(tail));
  // cudaFree(data) is left to process teardown, after the RegisteredMemory and channel objects.
  std::cerr << "CORRECTNESS_PASS rank=" << rank << "\n";
  return 0;
}
catch (const std::exception &e)
{
  std::cerr << "FATAL " << e.what() << "\n";
  return 1;
}
