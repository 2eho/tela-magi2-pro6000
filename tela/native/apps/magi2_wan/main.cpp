#include "models/wan_vae/wan_vae.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tela;
namespace {
struct Buffer {
  void* p{};
  explicit Buffer(std::size_t bytes){if(bytes)CUDA_CHECK(cudaMalloc(&p,bytes));}
  ~Buffer(){if(p)(void)cudaFree(p);}
  Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
  float* f()const{return static_cast<float*>(p);}
};
int integer(const char* value){
  std::size_t n{};const std::string s(value);int v=std::stoi(s,&n);
  if(n!=s.size()||v<0)throw std::runtime_error("invalid nonnegative integer");
  return v;
}
int dim(const TensorView& v,int i){
  if(v.shape.size()!=4||v.shape[i]<=0||v.shape[i]>std::numeric_limits<int>::max()/16)
    throw std::runtime_error("invalid Wan VAE shape");
  return int(v.shape[i]);
}
std::size_t count(const std::vector<std::int64_t>& shape){
  std::size_t n=1;
  for(const auto d:shape){
    if(d<=0||std::uint64_t(d)>std::numeric_limits<std::size_t>::max()/n/sizeof(float))
      throw std::runtime_error("Wan VAE tensor overflow");
    n*=std::size_t(d);
  }
  return n;
}
}
int main(int argc,char** argv){
  if(argc<5||argc>7){
    std::cerr<<"usage: tela-magi2-wan encode|decode VAE.safetensors IN.safetensors OUT.safetensors [DEVICE=0] [TILE_PX=0]\n";
    return 2;
  }
  try{
    const std::string mode=argv[1];
    if(mode!="encode"&&mode!="decode")throw std::runtime_error("mode must be encode or decode");
    if(std::filesystem::exists(argv[4]))throw std::runtime_error("output already exists");
    const int device=argc>5?integer(argv[5]):0,tile=argc>6?integer(argv[6]):0;
    if(tile&&tile%16)throw std::runtime_error("tile size must be multiple of 16");
    gpu::DeviceGuard dev(device);
    gpu::Stream stream(true,true);const auto s=stream.get();
    Safetensors input(argv[3]);
    const auto& v=input.at(mode=="encode"?"rgb":"z");
    if(v.dtype!=Dtype::f32||v.bytes!=count(v.shape)*sizeof(float))throw std::runtime_error("input must be F32");
    const int a=dim(v,0),b=dim(v,1),h=dim(v,2),w=dim(v,3);
    Buffer src(v.bytes);
    CUDA_CHECK(cudaMemcpyAsync(src.p,v.data,v.bytes,cudaMemcpyHostToDevice,s));
    std::vector<std::int64_t> shape;
    std::vector<float> result;
    if(mode=="encode"){
      if(b!=3||h%16||w%16||(a-1)%4)throw std::runtime_error("encode expects [1+4k,3,H,W], H/W divisible by 16");
      auto model=wan_vae::Encoder::load(argv[2],s);
      if(model->config().z_dim!=48)throw std::runtime_error("MAGI-2 requires Wan2.2 48-channel latents");
      shape={48,1+(a-1)/4,h/16,w/16};
      result.resize(count(shape));Buffer out(result.size()*sizeof(float));
      Arena scratch;scratch.resize(model->scratch_bytes(a,h,w,false,tile));
      auto c=nn::Ctx::over(scratch.at(0),scratch.capacity(),s);
      model->encode(c,src.f(),a,h,w,out.f(),nullptr,s,tile);
      CUDA_CHECK(cudaMemcpyAsync(result.data(),out.p,result.size()*sizeof(float),cudaMemcpyDeviceToHost,s));
      CUDA_CHECK(cudaStreamSynchronize(s));
    }else{
      if(a!=48)throw std::runtime_error("decode expects [48,T,H,W]");
      auto model=wan_vae::Decoder::load(argv[2],s);
      if(model->config().z_dim!=48||model->config().is_student)
        throw std::runtime_error("MAGI-2 native Wan mode expects the full Wan2.2 teacher decoder");
      shape={wan_vae::Decoder::output_frames(b),3,h*16,w*16};
      result.resize(count(shape));Buffer out(result.size()*sizeof(float));
      Arena scratch;scratch.resize(model->scratch_bytes(b,h,w,false,tile));
      auto c=nn::Ctx::over(scratch.at(0),scratch.capacity(),s);
      model->decode(c,src.f(),b,h,w,out.f(),nullptr,s,tile);
      CUDA_CHECK(cudaMemcpyAsync(result.data(),out.p,result.size()*sizeof(float),cudaMemcpyDeviceToHost,s));
      CUDA_CHECK(cudaStreamSynchronize(s));
    }
    TensorView view{Dtype::f32,shape,reinterpret_cast<const std::byte*>(result.data()),result.size()*sizeof(float),0};
    std::vector<std::pair<std::string,TensorView>> tensors{{mode=="encode"?"z":"rgb",std::move(view)}};
    write_safetensors(argv[4],tensors);
    return 0;
  }catch(const std::exception& e){std::cerr<<"magi2 Wan: "<<e.what()<<'\n';return 1;}
}
