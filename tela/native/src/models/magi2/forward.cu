#include "models/magi2/forward.h"
#include "models/magi2/expert_plan.h"
#include "models/common/liteca.h"
#include "models/common/spectral.h"
#include "models/common/spectral_kernels.h"
#include "gpu/memory_plan.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "core/pinned_uploader.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_expert.h"
#include "kernels/flash/flash.h"
#include "kernels/attn/phases.h"
#include "kernels/common/launch.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {
using B = __nv_bfloat16;
using S = cudaStream_t;
constexpr int k_threads=256;
std::size_t product(std::size_t a,std::size_t b) {
  if (a && b>std::numeric_limits<std::size_t>::max()/a) throw std::overflow_error("magi2 tensor size overflow");
  return a*b;
}
std::size_t size(int rows,int cols) {
  if(rows<0||cols<0) throw std::runtime_error("magi2 negative shape");
  return product(std::size_t(rows),std::size_t(cols));
}
int grids(std::size_t n) { return int(std::min<std::size_t>((n+255)/256,65535)); }
void launch_check(){ CUDA_CHECK(cudaGetLastError()); }
template<class T> struct Device {
  T* p{}; std::size_t n{};
  explicit Device(std::size_t count=0):n(count) {
    if(n) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p),product(n,sizeof(T))));
  }
  ~Device() { if(p) (void)cudaFree(p); }
  Device(const Device&)=delete; Device& operator=(const Device&)=delete;
  Device(Device&& x) noexcept:p(std::exchange(x.p,nullptr)),n(std::exchange(x.n,0)){}
  Device& operator=(Device&& x) noexcept {
    if(this!=&x){if(p)(void)cudaFree(p);p=std::exchange(x.p,nullptr);n=std::exchange(x.n,0);}
    return *this;
  }
  T* get() const {return p;}
  void zero(S s) const { if(n) CUDA_CHECK(cudaMemsetAsync(p,0,n*sizeof(T),s)); }
  void copy(const T* host,S s) const {if(n) CUDA_CHECK(cudaMemcpyAsync(p,host,n*sizeof(T),cudaMemcpyHostToDevice,s));}
};
template<class T> constexpr Dtype dtype() {
  if constexpr(std::is_same_v<T,float>) return Dtype::f32;
  else return Dtype::bf16;
}
template<class T> constexpr cudaDataType_t cuda_type() {
  if constexpr(std::is_same_v<T,float>) return CUDA_R_32F;
  else return CUDA_R_16BF;
}
template<class T> Device<T> upload(const Safetensors& ws,const std::string& key,
                           std::initializer_list<std::int64_t> shape,S s) {
  const auto& t=expect_tensor(ws,key,dtype<T>(),shape);
  if(t.bytes%sizeof(T)) throw std::runtime_error("unaligned weight "+key);
  Device<T> d(t.bytes/sizeof(T));
  d.copy(reinterpret_cast<const T*>(t.data),s);
  return d;
}
// Stream one packed matrix slice into BF16 for the conservative fallback.
// Packed NVFP4 stays packed on disk/PCIe; the opt-in native path uses Tela FP4 GEMM.
struct PackedScratch {
  Device<std::uint8_t> codes,scales;
  explicit PackedScratch(std::size_t elems):codes(elems/2),scales(elems/16){}
};
void unpack_nvfp4(const std::uint8_t* codes,const std::uint8_t* scales,float global,
                  B* out,int rows,int cols,PackedScratch&,S,PinnedUploader* = nullptr,const Safetensors* = nullptr);
float read_global(const TensorView& t,std::size_t i) {
  if(t.dtype!=Dtype::f32 || i>=t.bytes/sizeof(float))throw std::runtime_error("magi2 invalid global NVFP4 scale");
  float v;std::memcpy(&v,t.data+i*sizeof(float),sizeof(float));
  if(!std::isfinite(v)||v<=0.f)throw std::runtime_error("magi2 invalid scale value");
  return v;
}
void require_nvfp4_meta(const Safetensors& ws,const std::string& prefix) {
  const auto& meta=ws.at(prefix+".comfy_quant");
  if(meta.dtype!=Dtype::u8 || meta.bytes>4096 ||
     std::string_view(reinterpret_cast<const char*>(meta.data),meta.bytes).find("\"nvfp4\"")==std::string_view::npos)
    throw std::runtime_error("magi2 unrecognized packed format: "+prefix);
}
template<class T> Device<T> grouped_weight(const Safetensors& ws,const std::string& key,
                                           int groups,int group,int out,int in,S s) {
  const auto& raw=ws.at(key);
  Device<T> d(size(out,in));
  if constexpr(std::is_same_v<T,B>) {
    if(raw.dtype==Dtype::u8) {
      if(out%128 || in%64 || !key.ends_with(".weight"))throw std::runtime_error("magi2 unsupported NVFP4 grouped matrix: "+key);
      const auto prefix=key.substr(0,key.size()-7);
      require_nvfp4_meta(ws,prefix);
      const auto& q=expect_tensor(ws,key,Dtype::u8,{std::int64_t(groups)*out,in/2});
      const auto& sc=expect_tensor(ws,prefix+".weight_scale",Dtype::f8_e4m3,{std::int64_t(groups)*out,in/16});
      const auto& gs=expect_tensor(ws,prefix+".weight_scale_2",Dtype::f32,std::initializer_list<std::int64_t>{});
      PackedScratch scratch(d.n);
      unpack_nvfp4(reinterpret_cast<const std::uint8_t*>(q.data)+std::size_t(group)*d.n/2,
                   reinterpret_cast<const std::uint8_t*>(sc.data)+std::size_t(group)*d.n/16,
                   read_global(gs,0),d.get(),out,in,scratch,s);
      return d;
    }
  }
  const auto& t=expect_tensor(ws,key,dtype<T>(),{std::int64_t(groups)*out,in});
  d.copy(reinterpret_cast<const T*>(t.data)+std::size_t(group)*d.n,s);
  return d;
}
template<class T> void gemm(const T* x,const T* w,T* y,int m,int n,int k,S s,const T* bias=nullptr) {
  if(!m) return;
  linear::DenseGemm g{};
  g.w=w;g.x=x;g.y=y;g.bias=bias;g.m=m;g.n=n;g.k=k;
  g.ab_type=cuda_type<T>();g.cd_type=cuda_type<T>();
  g.compute=CUBLAS_COMPUTE_32F;
  linear::dense_gemm(g,s);
}
__device__ float f(B x){return __bfloat162float(x);}
__device__ B b(float x){return __float2bfloat16_rn(x);}
__device__ float sig(float x){return 1.f/(1.f+expf(-x));}
template<class R> __device__ float to_float(R x){if constexpr(std::is_same_v<R,B>)return f(x);else return x;}
template<class R> __device__ R from_float(float x){if constexpr(std::is_same_v<R,B>)return b(x);else return x;}

__device__ float e2m1(unsigned char v){
  const int m=v&7;
  const float magnitude=m==0?0.f:m==1?0.5f:m==2?1.f:m==3?1.5f:m==4?2.f:m==5?3.f:m==6?4.f:6.f;
  return v&8?-magnitude:magnitude;
}
__device__ float e4m3(unsigned char v){
  const int exp=(v>>3)&15,mant=v&7;
  if(v&128 || v==127) return nanf("");
  return exp==0?float(mant)/512.f:ldexpf(1.f+float(mant)/8.f,exp-7);
}
__global__ void dequant_nvfp4_kernel(const unsigned char* q,const unsigned char* sc,float gs,
                                      B* out,int cols,std::size_t n){
  const auto blocks=std::size_t(cols)/16;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=i/cols,c=i%cols,bk=c/16;
    const auto idx=((((r/128)*(blocks/4)+bk/4)*32+r%32)*4+(r%128)/32)*4+bk%4;
    const auto byte=q[r*(cols/2)+c/2];
    const unsigned char code=c%2?byte&15u:byte>>4;
    out[i]=b(e2m1(code)*(e4m3(sc[idx])*gs));
  }
}
void stream_weight(void* dst,const void* ptr,std::size_t bytes,S s,PinnedUploader* up,const Safetensors* ws){
  if(up){
    if(!ws)throw std::runtime_error("magi2 missing mapped source");
    up->upload(dst,ws->slice(ptr,bytes),s);
  }else CUDA_CHECK(cudaMemcpyAsync(dst,ptr,bytes,cudaMemcpyHostToDevice,s));
}
void unpack_nvfp4(const std::uint8_t* codes,const std::uint8_t* scales,float global,
                  B* out,int rows,int cols,PackedScratch& mem,S s,PinnedUploader* up,const Safetensors* ws){
  const auto n=size(rows,cols);
  if(rows%128 || cols%64 || mem.codes.n<n/2 || mem.scales.n<n/16)throw std::runtime_error("magi2 invalid NVFP4 staging shape");
  stream_weight(mem.codes.get(),codes,n/2,s,up,ws);
  stream_weight(mem.scales.get(),scales,n/16,s,up,ws);
  dequant_nvfp4_kernel<<<grids(n),k_threads,0,s>>>(mem.codes.get(),mem.scales.get(),global,out,cols,n);launch_check();
}
template<class In,class Out> __global__ void cast_kernel(const In* x,Out* y,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)
    y[i]=from_float<Out>(to_float(x[i]));
}
template<class In,class Out> void convert(const In* x,Out* y,std::size_t n,S s){
  if(n){cast_kernel<<<grids(n),k_threads,0,s>>>(x,y,n);launch_check();}
}
template<class Out> __global__ void rms_kernel(const B* x,Out* y,int width,const float* w) {
  __shared__ float ss[k_threads];
  const int row=int(blockIdx.x), tid=int(threadIdx.x);
  const B* src=x+std::size_t(row)*width;
  float v=0.f;
  for(int j=tid;j<width;j+=k_threads){const float q=f(src[j]);v+=q*q;}
  ss[tid]=v;__syncthreads();
  for(int k=k_threads/2;k;k/=2){if(tid<k)ss[tid]+=ss[tid+k];__syncthreads();}
  const float inv=rsqrtf(ss[0]/width+1e-6f);
  Out* dst=y+std::size_t(row)*width;
  for(int j=tid;j<width;j+=k_threads) dst[j]=from_float<Out>(f(src[j])*inv*(w?w[j]:1.f));
}
template<class Out> void rms(const B* x,Out* y,int rows,int width,const float* w,S s){
  if(rows){rms_kernel<<<unsigned(rows),k_threads,0,s>>>(x,y,width,w);launch_check();}
}
struct Groups{
  int rows{};std::array<int,3> len{};
  struct Range{int start,count;};
  Range range(int groups,int g)const{
    if(groups==1) return {0,rows};
    return {g==0?0:g==1?len[0]:len[0]+len[1],len[g]};
  }
};
// Repack community NVFP4 to Tela's packed matrix layout without expanding
// the weight matrix. Original FP32 global scale is preserved verbatim.
// Direct community scale-swizzle -> Tela K64/N packed uint32 layout.
// Output rows are multiples of 128, so Tela scale_row_stride(rows)==rows.
__global__ void repack_native(const std::uint32_t* q,const std::uint32_t* sc,
    std::uint32_t* out_q,std::uint32_t* out_sc,int rows,int k64,std::size_t words,
    float* global,float gs){
  const auto base=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const auto stride=std::size_t(gridDim.x)*blockDim.x;
  for(std::size_t i=base;i<words;i+=stride){
    const auto v=q[i];out_q[i]=((v&0xf0f0f0f0u)>>4)|((v&0x0f0f0f0fu)<<4);
  }
  for(std::size_t i=base;i<std::size_t(rows)*k64;i+=stride){
    const auto bk=i/rows,row=i%rows;
    const auto from=(((row/128)*k64+bk)*32+row%32)*4+(row%128)/32;
    out_sc[i]=sc[from];
  }
  if(base==0)*global=gs;
}
struct NativeFp4 {
  Device<std::uint8_t> mem;
  linear::Weight w{};
  NativeFp4(int rows,int cols,std::uint8_t* storage)
      : w(linear::nvfp4::place_weight(storage,rows,cols,0,false)) {}
  NativeFp4(int rows,int cols,bool enabled):mem(enabled?linear::nvfp4::weight_bytes(rows,cols,false):0){
    if(enabled)w=linear::nvfp4::place_weight(mem.get(),rows,cols,0,false);
  }
};
void load_native_fp4(const std::uint8_t* q,const std::uint8_t* sc,float gs,NativeFp4& dst,
                     PackedScratch& scratch,S s,PinnedUploader* up,const Safetensors* ws){
  const auto n=size(dst.w.rows,dst.w.cols);
  if(!n || dst.w.rows%128 || dst.w.cols%64 || scratch.codes.n<n/2 ||
     scratch.scales.n<n/16) throw std::runtime_error("magi2 incompatible native FP4 shape");
  if(up){
    if(!ws)throw std::runtime_error("magi2 missing mapped source");
    const DevCopy copies[]{{scratch.codes.get(),ws->slice(q,n/2)},
                           {scratch.scales.get(),ws->slice(sc,n/16)}};
    up->upload_batch(copies,s);
  }else{
    stream_weight(scratch.codes.get(),q,n/2,s,nullptr,ws);
    stream_weight(scratch.scales.get(),sc,n/16,s,nullptr,ws);
  }
  repack_native<<<grids(n/8),k_threads,0,s>>>(
      reinterpret_cast<const std::uint32_t*>(scratch.codes.get()),
      reinterpret_cast<const std::uint32_t*>(scratch.scales.get()),
      static_cast<std::uint32_t*>(dst.w.codes),
      reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(dst.w.block_scale)),
      dst.w.rows,dst.w.cols/64,n/8,dst.w.scale,gs);launch_check();
}
void gemm_native_fp4(const B* x,const NativeFp4& weights,B* out,int rows,Device<std::uint8_t>& scratch,S s){
  const auto needed=linear::nvfp4::coded_bytes(linear::Input::plain,rows,weights.w.cols,linear::Path::base);
  if(scratch.n<needed)throw std::runtime_error("magi2 native FP4 activation buffer too small");
  const auto coded=linear::nvfp4::quantize(linear::Input::plain,x,rows,weights.w.cols,scratch.get(),s,0,nullptr,linear::Path::base);
  linear::nvfp4::multiply(coded,weights.w,out,s,linear::Path::base);
}
// A dense packed matrix stays compressed from mmap through the native
// multiply. Non-quantized tensors and non-aligned matrices retain BF16.
struct DenseMatrix {
  int out{},in{};
  Device<B> bf;
  NativeFp4 packed;
  DenseMatrix(const Safetensors& ws,const std::string& key,int groups,int group,int o,int i,bool native,S st)
      :out(o),in(i),packed(o,i,native&&ws.at(key).dtype==Dtype::u8&&o%128==0&&i%64==0){
    if(!packed.mem.n){bf=grouped_weight<B>(ws,key,groups,group,o,i,st);return;}
    if(!key.ends_with(".weight"))throw std::runtime_error("magi2 unsupported packed dense weight");
    const auto prefix=key.substr(0,key.size()-7);
    require_nvfp4_meta(ws,prefix);
    const auto& q=expect_tensor(ws,key,Dtype::u8,{std::int64_t(groups)*o,i/2});
    const auto& sc=expect_tensor(ws,prefix+".weight_scale",Dtype::f8_e4m3,{std::int64_t(groups)*o,i/16});
    const auto& gs=expect_tensor(ws,prefix+".weight_scale_2",Dtype::f32,{});
    const auto n=size(o,i);
    PackedScratch staging(n);
    load_native_fp4(reinterpret_cast<const std::uint8_t*>(q.data)+std::size_t(group)*n/2,
        reinterpret_cast<const std::uint8_t*>(sc.data)+std::size_t(group)*n/16,
        read_global(gs,0),packed,staging,st,nullptr,&ws);
    // staging lifetime includes all asynchronous repacking.
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
  std::size_t scratch_bytes(int rows)const{
    return packed.mem.n?linear::nvfp4::coded_bytes(linear::Input::plain,rows,in):0;
  }
  void apply(const B* x,B* y,int rows,Device<std::uint8_t>& scratch,S s)const{
    if(packed.mem.n)gemm_native_fp4(x,packed,y,rows,scratch,s);
    else gemm(x,bf.get(),y,rows,out,in,s);
  }
};
void group_linear(const Safetensors& ws,const std::string& key,const Groups& g,int ng,
                  const B* x,B* y,int in,int out,S s,bool native=false,int chunk=1024) {
  for(int m=0;m<ng;++m) {
    const auto r=g.range(ng,m);if(!r.count)continue;
    DenseMatrix w(ws,key,ng,m,out,in,native,s);
    // Limit the temporary packed activation memory; BF16 uses the full GEMM.
    const int block=w.packed.mem.n?std::min(chunk,r.count):r.count;
    Device<std::uint8_t> scratch(w.scratch_bytes(block));
    for(int i=0;i<r.count;i+=block){
      const int n=std::min(block,r.count-i);
      w.apply(x+size(r.start+i,in),y+size(r.start+i,out),n,scratch,s);
    }
  }
}
void group_rms(const Safetensors& ws,const std::string& key,const Groups& g,int ng,
               const B* x,B* y,int width,S s) {
  auto w=upload<float>(ws,key,{std::int64_t(ng)*width},s);
  for(int m=0;m<ng;++m) {const auto r=g.range(ng,m);
    rms(x+size(r.start,width),y+size(r.start,width),r.count,width,w.get()+size(m,width),s);}
}
void group_f32_from_bf(const Safetensors& ws,const std::string& key,const Groups& g,int ng,
                       const B* x,float* y,int in,int out,int chunk,S s) {
  Device<float> tmp(size(chunk,in));
  for(int m=0;m<ng;++m){auto r=g.range(ng,m);if(!r.count)continue;
    auto w=grouped_weight<float>(ws,key,ng,m,out,in,s);
    for(int i=0;i<r.count;i+=chunk){const int n=std::min(chunk,r.count-i), off=r.start+i;
      convert(x+size(off,in),tmp.get(),size(n,in),s);
      gemm(tmp.get(),w.get(),y+size(off,out),n,out,in,s);}
  }
}

__global__ void mhc_mix_kernel(const B* states,const float* logits,B* branch,B* post,B* residual,
                               int c,int rows) {
  const int t=int(blockIdx.x),j=int(threadIdx.x);
  if(t>=rows)return;
  __shared__ float pre[4], mat[16];
  if(j==0){
    const float* h=logits+std::size_t(t)*24;
    for(int i=0;i<4;++i){
      pre[i]=f(b(sig(h[i])));
      post[std::size_t(t)*4+i]=b(2.f*sig(h[4+i]));
      float maxval=h[8+4*i];
      for(int k=1;k<4;++k)maxval=fmaxf(maxval,h[8+4*i+k]);
      float sum=0;
      for(int k=0;k<4;++k){mat[4*i+k]=expf(h[8+4*i+k]-maxval);sum+=mat[4*i+k];}
      for(int k=0;k<4;++k)mat[4*i+k]=mat[4*i+k]/sum+1e-12f;
    }
    for(int n=0;n<20;++n){
      for(int k=0;k<4;++k){float sum=0;for(int i=0;i<4;++i)sum+=mat[4*i+k];
        for(int i=0;i<4;++i)mat[4*i+k]/=(sum+1e-12f);}
      for(int i=0;i<4;++i){float sum=0;for(int k=0;k<4;++k)sum+=mat[4*i+k];
        for(int k=0;k<4;++k)mat[4*i+k]/=(sum+1e-12f);}
    }
    for(int i=0;i<16;++i)residual[std::size_t(t)*16+i]=b(mat[i]);
  }
  __syncthreads();
  for(int k=j;k<c;k+=int(blockDim.x)){
    float v=0;for(int i=0;i<4;++i)v+=pre[i]*f(states[(std::size_t(t)*4+i)*c+k]);
    branch[std::size_t(t)*c+k]=b(v);
  }
}
// MAGI-2 has token-dependent mHC gates, unlike the static AdaLN tables
// used by H3. Observe real per-modality means of post (4) and residual (16)
// mixing coefficients and project their temporal changes into low rank banks.
struct LiteCaRecord {
  int video_begin{},video_count{},audio_begin{},audio_count{},rank{};
  const float* basis{}; // [rank,2,20] for one branch module
  float* banks{};      // modality-major [rank,active_modal_rows,4*hidden], FP32
  float* stats{};      // [2,20] for one branch module
};
__global__ void mhc_gate_stats(const B* post,const B* residual,LiteCaRecord rec){
  const int m=int(blockIdx.x),coef=int(blockIdx.y),tid=int(threadIdx.x);
  const int begin=m?rec.audio_begin:rec.video_begin;
  const int count=m?rec.audio_count:rec.video_count;
  const int n=min(count,64);
  __shared__ float sum[64];
  float value=0.f;
  if(tid<n){
    const int row=begin+int((std::int64_t(tid)*count)/n);
    value=coef<4?f(post[std::size_t(row)*4+coef]):f(residual[std::size_t(row)*16+coef-4]);
  }
  sum[tid]=value;__syncthreads();
  for(int off=32;off;off>>=1){if(tid<off)sum[tid]+=sum[tid+off];__syncthreads();}
  if(!tid)rec.stats[m*20+coef]=n?sum[0]/n:0.f;
}
template<bool Cache> __global__ void mhc_post_kernel(B* states,const B* branch,const B* post,const B* residual,int c,
                                std::size_t total,LiteCaRecord rec) {
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<total;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto t=i/c,k=i%c;
    float old[4]; for(int a=0;a<4;++a)old[a]=f(states[(t*4+a)*c+k]);
    const float branchval=f(branch[i]);
    // Fused low-rank correction accumulation while the pre-mix state and
    // branch value are already loaded. Only generated, non-locked AV rows.
    if constexpr(Cache){
    int compact=-1,modal=0;
    if(rec.banks){
      if(t>=std::size_t(rec.video_begin)&&t<std::size_t(rec.video_begin+rec.video_count))
        compact=int(t)-rec.video_begin;
      else if(t>=std::size_t(rec.audio_begin)&&t<std::size_t(rec.audio_begin+rec.audio_count)){
        compact=rec.video_count+int(t)-rec.audio_begin;modal=1;
      }
    }
    if(compact>=0){
      const auto elems=std::size_t(modal?rec.audio_count:rec.video_count)*4*c;
      const auto base=modal?std::size_t(rec.rank)*rec.video_count*4*c:0;
      const int local=modal?compact-rec.video_count:compact;
      for(int q=0;q<rec.rank;++q){
        const float* w=rec.basis+(q*2+modal)*20;
        float prev[4];
        const auto bank=base+std::size_t(q)*elems+std::size_t(local)*4*c+k;
        for(int a=0;a<4;++a)prev[a]=rec.banks[bank+std::size_t(a)*c];
        for(int a=0;a<4;++a){
          // Carry prior corrections through the actual residual mixing
          // matrix. Branch nonlinearity derivatives are not modeled; the
          // output-head TTC fit corrects the aggregate approximation.
          float v=w[a]*branchval;
          for(int z=0;z<4;++z){
            v=fmaf(w[4+a*4+z],old[z],v);
            v=fmaf(f(residual[t*16+a*4+z]),prev[z],v);
          }
          rec.banks[bank+std::size_t(a)*c]=v;
        }
      }
    }
    }
    for(int a=0;a<4;++a){
      float v=f(post[t*4+a])*branchval;
      for(int z=0;z<4;++z)v+=f(residual[t*16+a*4+z])*old[z];
      states[(t*4+a)*c+k]=b(v);
    }
  }
}
struct Mhc {
  Device<B> x,post,res;
  Mhc(int n,int c):x(size(n,c)),post(size(n,4)),res(size(n,16)){}
};
void mhc_pre(const Safetensors& ws,const std::string& p,const Groups& g,int ng,
             const B* states,Mhc& out,int c,int chunk,S s) {
  const int wide=c*4;
  auto bias=upload<float>(ws,p+"bias",{24},s);
  Device<float> norm(size(chunk,wide)),logits(size(chunk,24));
  for(int m=0;m<ng;++m){auto r=g.range(ng,m);if(!r.count)continue;
    auto w=grouped_weight<float>(ws,p+"proj.weight",ng,m,24,wide,s);
    for(int i=0;i<r.count;i+=chunk){const int n=std::min(chunk,r.count-i),off=r.start+i;
      rms(states+size(off,wide),norm.get(),n,wide,nullptr,s);
      gemm(norm.get(),w.get(),logits.get(),n,24,wide,s,bias.get());
      mhc_mix_kernel<<<unsigned(n),k_threads,0,s>>>(states+size(off,wide),logits.get(),
           out.x.get()+size(off,c),out.post.get()+size(off,4),out.res.get()+size(off,16),c,n);
      launch_check();}
  }
}
void mhc_post(B* states,const B* branch,const Mhc& m,int rows,int c,S s,LiteCaRecord rec={}){
  const auto n=size(rows,c);
  if(rec.stats){mhc_gate_stats<<<dim3(2,20),64,0,s>>>(m.post.get(),m.res.get(),rec);launch_check();}
  if(rec.banks)mhc_post_kernel<true><<<grids(n),k_threads,0,s>>>(states,branch,m.post.get(),m.res.get(),c,n,rec);
  else mhc_post_kernel<false><<<grids(n),k_threads,0,s>>>(states,branch,m.post.get(),m.res.get(),c,n,rec);
  launch_check();
}

// Coordinates follow upstream FourierRope. The rotary width differs from the
// attention head dim: 6144 / 64 => 96 rotated Q/K features; head dim = 128.
__global__ void rope_kernel(const float* coords,float2* out,int rows,int axes,int bands,int stride,std::size_t total){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<total;i+=std::size_t(gridDim.x)*blockDim.x){
    const int pairs=axes*bands, row=int(i/pairs), pair=int(i%pairs);
    const int axis=pair/bands, band=pair%bands;
    const auto* z=coords+std::size_t(row)*stride;
    const int first=axes==4?1:0;
    float pos;
    if(first&&axis==0)pos=z[0];
    else {
      const int a=axis-first;const float n=z[first+3+a],ref=z[first+6+a];
      const float scale=(n==1.f&&ref==1.f)?1.f:(ref-1.f)/(n-1.f);
      const float center=a==0?0.f:(n-1.f)*0.5f;
      pos=(z[first+a]-center)*scale;
    }
    float si,co; sincosf(pos*powf(10000.f,-float(band)/bands),&si,&co);
    out[i]=make_float2(co,si);
  }
}

__global__ void unpack_qkv(const B* qkv,const float* q_norm,const float* k_norm,const float2* rope,
                           const std::uint32_t* sorted_to_original,B* q,B* k,B* v,
                           int qh,int kh,int pairs,int rows,int groups,int len0,int len1) {
  const int r=int(blockIdx.x),slot=int(blockIdx.y), j=int(threadIdx.x); // 128-wide
  if(r>=rows)return;
  const int d=128, qcols=qh*d,kcols=kh*d, width=qcols+2*kcols;
  const unsigned orig=sorted_to_original[r];
  const auto* src=qkv+std::size_t(r)*width+slot*d;
  if(slot>=qh+kh){v[(std::size_t(orig)*kh+(slot-qh-kh))*d+j]=src[j];return;}
  __shared__ float ss[128], val[128];
  const float z=f(src[j]); ss[j]=z*z;__syncthreads();
  for(int step=64;step;step/=2){if(j<step)ss[j]+=ss[j+step];__syncthreads();}
  const int m=groups==1?0:(r<len0?0:r<len0+len1?1:2);
  const float* norm=slot<qh?q_norm:k_norm;
  val[j]=z*rsqrtf(ss[0]/128.f+1e-6f)*norm[m*d+j];__syncthreads();
  float out=val[j];
  const float2* cs=rope+std::size_t(orig)*pairs;
  if(j<pairs)out=val[j]*cs[j].x-val[j+pairs]*cs[j].y;
  else if(j<2*pairs){const auto t=cs[j-pairs];out=val[j-pairs]*t.y+val[j]*t.x;}
  if(slot<qh)q[(std::size_t(orig)*qh+slot)*d+j]=b(out);
  else k[(std::size_t(orig)*kh+slot-qh)*d+j]=b(out);
}
__global__ void gate_reorder(const B* seq,const float* gate,const std::uint32_t* sorted_to_original,
                             B* sorted,int heads,int d,std::size_t n) {
  const int width=heads*d;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=i/width,j=i%width;const auto h=j/d;
    sorted[i]=b(f(seq[std::size_t(sorted_to_original[r])*width+j])*sig(gate[r*heads+h]));
  }
}
// Conservative block-local approximation. Protect the complete first frame,
// audio, text and reference rows (both query and key directions). Mixed boundary
// query blocks stay full. This is NOT content-adaptive Sol Attention.
struct AttentionTiles {
  Device<std::int32_t> offsets,indices;
  int video_rows{},locked_rows{};
  AttentionTiles(int rows,int video,int locked,int radius,int anchor_stride,S s):video_rows(video),locked_rows(locked){
    if(!radius)return;
    if(video<=0||video>rows||locked<0||locked>video||radius<0||anchor_stride<0)
      throw std::runtime_error("magi2 invalid sparse video range");
    constexpr int tile=64;
    const int n=int((std::int64_t(rows)+tile-1)/tile);
    std::vector<std::int32_t> o{0},idx;
    for(int q=0;q<n;++q){
      const std::int64_t q0=std::int64_t(q)*tile,q1=std::min<std::int64_t>(q0+tile,rows);
      const bool global=q0<locked||q1>video;
      for(int k=0;k<n;++k){
        const std::int64_t k0=std::int64_t(k)*tile,k1=std::min<std::int64_t>(k0+tile,rows);
        const bool protected_key=k0<locked||k1>video;
        const bool local=k1>q0-radius&&k0<q1+radius;
        if(global||protected_key||local||(anchor_stride&&k%anchor_stride==0)){
          if(idx.size()>=std::size_t(std::numeric_limits<std::int32_t>::max()))
            throw std::runtime_error("magi2 sparse tile list overflow");
          idx.push_back(k);
        }
      }
      o.push_back(int(idx.size()));
    }
    if(idx.size()==std::size_t(n)*n)return; // no sparse gain
    offsets=Device<std::int32_t>(o.size());indices=Device<std::int32_t>(idx.size());
    offsets.copy(o.data(),s);indices.copy(idx.data(),s);
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
};
// Centroids reuse original GQA KV heads; no 8x expansion to query heads.
__global__ void pool_adaptive_kv(const B* k,const B* v,B* pk,B* pv,int valid,int heads){
  const int tile=int(blockIdx.x),h=int(blockIdx.y),d=int(threadIdx.x);
  const int begin=tile*64,end=min(begin+64,valid);
  float sk=0.f,sv=0.f;
  for(int row=begin;row<end;++row){
    const auto i=(std::size_t(row)*heads+h)*128+d;
    sk+=f(k[i]);sv+=f(v[i]);
  }
  const auto out=(std::size_t(tile)*heads+h)*128+d;
  pk[out]=b(sk/float(end-begin));pv[out]=b(sv/float(end-begin));
}
__global__ void centered_sinks(const B* q,const float* mean,const float* sinks,float* out,int rows,int qh,int kh){
  const auto task=std::size_t(blockIdx.x)*4+threadIdx.x/32;
  const int lane=int(threadIdx.x)&31;
  if(task>=std::size_t(rows)*qh)return;
  const int h=int(task%qh),kv=h/(qh/kh);
  float dot=0.f;
  for(int d=lane;d<128;d+=32)dot=fmaf(f(q[task*128+d]),mean[kv*128+d],dot);
  for(int off=16;off;off>>=1)dot+=__shfl_down_sync(0xffffffff,dot,off);
  if(!lane)out[task]=sinks[h]-dot*0.08838834764831845f;
}
void native_fp4_gqa(const flash::Args& full,int begin,int end,S s){
  const int n=end-begin;
  if(n<=0){flash::attend(full,s);return;}
  const int qh=full.q_heads,kh=full.kv_heads;
  // One set of quantized operands per KV head; queries mapped in the native
  // SM120 kernel. No GQA expansion. Preserve exact protected *query* rows.
  attn::Source src{};src.q=full.q+std::size_t(begin)*full.row_stride;src.k=full.k;src.v=full.v;
  src.row_stride=full.row_stride;src.kv_row_stride=full.kv_row_stride;src.head_stride=128;
  src.input=attn::Input::normed;src.queries=n;src.kv_heads=kh;
  Device<std::uint8_t> mem(attn::dense_bytes(attn::Path::mma_fp4,full.kv_rows,kh));
  auto packed=attn::carve_dense(attn::Path::mma_fp4,mem.get(),full.kv_rows,kh);
  attn::prepare_dense_fp4_120a(src,nullptr,full.kv_rows,kh,packed,attn::Fp4PvMode::fp4,s);
  Device<float> sink(size(n,qh));
  centered_sinks<<<int((sink.n+3)/4),128,0,s>>>(src.q,packed.k_mean,full.head_sinks,sink.get(),n,qh,kh);launch_check();
  src.centered_sink_logits=sink.get();
  attn::Device device{kernels::device_sm_count(),std::size_t(kernels::device_smem_per_sm()),kernels::device_l2_bytes()};
  attn::run_dense_fp4_120a(src,nullptr,n,qh,packed,attn::pick_fp4_shape_120a(device,attn::Fp4PvMode::fp4),
      attn::Fp4PvMode::fp4,full.out+std::size_t(begin)*qh*128,s,qh,full.kv_rows);
  auto exact=[&](int first,int count){
    if(!count)return;auto a=full;a.q+=std::size_t(first)*a.row_stride;
    a.out+=std::size_t(first)*qh*128;a.rows=count;
    flash::attend(a,s);
  };
  exact(0,begin);exact(end,full.rows-end);
}
template<class StageExperts>
void attention(const ArchConfig& a,const Safetensors& ws,const std::string& p,const Groups& g,int ng,
               const B* h,B* out,const std::uint32_t* perm,const float2* rope,int pairs,
               int valid,int chunk,bool native_dense,const AttentionTiles* tiles,const ForwardOptions* adaptive,
               S s,StageExperts&& stage_experts) {
  const int c=a.hidden,qh=a.attention_q,kh=a.attention_kv,d=a.attention_head_dim;
  const int qcols=qh*d,kcols=kh*d,wide=qcols+2*kcols,rows=g.rows;
  Device<B> x(size(rows,c));group_rms(ws,p+"pre_norm.weight",g,ng,h,x.get(),c,s);
  Device<float> gate(size(rows,qh));group_f32_from_bf(ws,p+"linear_g.weight",g,ng,x.get(),gate.get(),c,qh,chunk,s);
  Device<B> qkv(size(rows,wide));group_linear(ws,p+"linear_qkv.weight",g,ng,x.get(),qkv.get(),c,wide,s,native_dense,chunk);
  auto qn=upload<float>(ws,p+"q_norm.weight",{std::int64_t(ng)*d},s);
  auto kn=upload<float>(ws,p+"k_norm.weight",{std::int64_t(ng)*d},s);
  auto sinks=upload<float>(ws,p+"sinks",{qh},s);
  Device<B> q(size(rows,qcols)),k(size(rows,kcols)),v(size(rows,kcols));
  unpack_qkv<<<dim3(unsigned(rows),unsigned(qh+2*kh)),128,0,s>>>(qkv.get(),qn.get(),kn.get(),rope,perm,
      q.get(),k.get(),v.get(),qh,kh,pairs,rows,ng,g.len[0],g.len[1]);launch_check();
  // Unpack has consumed QKV on this stream. Its allocation fits the smaller
  // attention result, including zeroes for rows outside the valid prefix.
  B* seq=qkv.get();
  CUDA_CHECK(cudaMemsetAsync(seq,0,q.n*sizeof(B),s));
  flash::Args args{};
  args.q=q.get();args.k=k.get();args.v=v.get();args.rows=valid;args.kv_rows=valid;
  args.q_heads=qh;args.kv_heads=kh;args.head_dim=d;
  args.row_stride=qcols;args.kv_row_stride=kcols;args.head_stride=d;args.kv_head_stride=d;
  args.mask=flash::Mask::full;args.out=seq;args.head_sinks=sinks.get();
  Device<B> pooled_k,pooled_v;
  if(tiles&&adaptive&&adaptive->fp4_attention&&tiles->video_rows>tiles->locked_rows){
    native_fp4_gqa(args,tiles->locked_rows,tiles->video_rows,s);
  }else if(tiles&&adaptive&&adaptive->adaptive_attention&&tiles->video_rows>tiles->locked_rows){
    const int nt=(valid+63)/64;
    pooled_k=Device<B>(size(nt,kcols));pooled_v=Device<B>(size(nt,kcols));
    pool_adaptive_kv<<<dim3(nt,kh),128,0,s>>>(k.get(),v.get(),pooled_k.get(),pooled_v.get(),valid,kh);launch_check();
    args.pooled_k=pooled_k.get();args.pooled_v=pooled_v.get();
    args.adaptive_begin=tiles->locked_rows;args.adaptive_end=tiles->video_rows;
    args.adaptive_tau=adaptive->adaptive_tau;args.adaptive_local_tiles=adaptive->adaptive_local_tiles;
  }else if(tiles){args.tile_offsets=tiles->offsets.get();args.tile_indices=tiles->indices.get();}
  if(!(tiles&&adaptive&&adaptive->fp4_attention&&tiles->video_rows>tiles->locked_rows))flash::attend(args,s);
  stage_experts();
  // Flash is the last reader of Q. Reuse it for the permuted output.
  gate_reorder<<<grids(q.n),k_threads,0,s>>>(seq,gate.get(),perm,q.get(),qh,d,q.n);launch_check();
  group_linear(ws,p+"linear_proj.weight",g,ng,q.get(),out,qcols,c,s,native_dense,chunk);
}
__global__ void swiglu7_kernel(const B* in,B* out,int width,std::size_t n) {
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=i/width,j=i%width;
    const float g=fminf(f(in[r*2*width+j]),7.f);
    const float u=fminf(fmaxf(f(in[r*2*width+width+j]),-7.f),7.f);
    out[i]=b(g*sig(1.702f*g)*(u+1.f));
  }
}
void swiglu(const B* in,B* out,int rows,int width,S s){
  const auto n=size(rows,width);if(n){swiglu7_kernel<<<grids(n),k_threads,0,s>>>(in,out,width,n);launch_check();}
}
struct DenseCache {
  std::unordered_map<std::string,DenseMatrix> matrices;
  std::uint64_t bytes{};
  const DenseMatrix& get(const Safetensors& ws,const std::string& key,int groups,int group,
                         int out,int in,bool native,S s,std::optional<DenseMatrix>& temp,
                         std::uint64_t limit,std::uint64_t reserve){
    const auto id=key+"#"+std::to_string(group);
    if(auto it=matrices.find(id);it!=matrices.end())return it->second;
    temp.emplace(ws,key,groups,group,out,in,native,s);
    if(!temp->packed.mem.n||bytes>=limit||temp->packed.mem.n>limit-bytes)return *temp;
    if(::tela::cuda::device_vram_info().free_bytes<reserve)return *temp;
    bytes+=temp->packed.mem.n;
    return matrices.emplace(id,std::move(*temp)).first->second;
  }
};
void group_mlp(const Safetensors& ws,const std::string& gatekey,const std::string& downkey,
               const Groups& g,int ng,const B* x,B* y,int hidden,int width,int chunk,bool native_dense,S s,
               DenseCache* cache=nullptr,const ForwardOptions* opts=nullptr){
  Device<B> tmp(size(chunk,2*width)),act(size(chunk,width));
  for(int m=0;m<ng;++m){
    const auto r=g.range(ng,m);if(!r.count)continue;
    std::optional<DenseMatrix> gate,down;
    auto matrix=[&](const std::string& key,int o,int i,std::optional<DenseMatrix>& temp)->const DenseMatrix&{
      if(cache&&opts&&opts->dense_cache_bytes)
        return cache->get(ws,key,ng,m,o,i,native_dense,s,temp,opts->dense_cache_bytes,opts->cache_reserve_bytes);
      return temp.emplace(ws,key,ng,m,o,i,native_dense,s);
    };
    const auto& wg=matrix(gatekey,2*width,hidden,gate);
    const auto& wd=matrix(downkey,hidden,width,down);
    Device<std::uint8_t> scratch(std::max(wg.scratch_bytes(chunk),wd.scratch_bytes(chunk)));
    for(int start=0;start<r.count;start+=chunk){
      const int n=std::min(chunk,r.count-start);
      const auto off=r.start+start;
      wg.apply(x+size(off,hidden),tmp.get(),n,scratch,s);
      swiglu(tmp.get(),act.get(),n,width,s);
      wd.apply(act.get(),y+size(off,hidden),n,scratch,s);
    }
  }
}
void dense_mlp(const ArchConfig& a,const Safetensors& ws,const std::string& p,const Groups& g,int ng,
               const B* h,B* y,int chunk,bool native_dense,S s,DenseCache& cache,const ForwardOptions& opts){
  Device<B> x(size(g.rows,a.hidden));group_rms(ws,p+"pre_norm.weight",g,ng,h,x.get(),a.hidden,s);
  group_mlp(ws,p+"gate_up_proj.weight",p+"down_proj.weight",g,ng,x.get(),y,a.hidden,a.dense_width,chunk,native_dense,s,&cache,&opts);
}

__global__ void gather_head(const B* x,B* out,int split,int d,int h,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=i/d,j=i%d;out[i]=x[r*split+h*d+j];
  }
}
__global__ void gather_expert(const B* head,const std::int32_t* tok,B* in,int d,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)
    in[i]=head[std::size_t(tok[i/d])*d+i%d];
}
__global__ void scatter_expert(float* acc,const B* out,const std::int32_t* tok,const std::int32_t* dst,const float* wt,
                               int d,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    // A single head/token cannot select the same expert twice. All expert
    // and chunk launches are ordered on one stream, so no atomic is needed.
    const auto r=i/d,j=i%d;acc[std::size_t(tok[r])*d+j]+=wt[dst[r]]*f(out[i]);
  }
}
#include "models/magi2/packed_io.cuh"
// Scale layout requires four-row alignment and the parent stride.
linear::Coded coded_rows(linear::Coded x,int start,int n) {
  if(start<0 || start%4 || n<=0 || n>x.rows-start || x.cols%64)
    throw std::invalid_argument("invalid grouped NVFP4 row span");
  x.codes=static_cast<const std::uint8_t*>(x.codes)+size(start,x.cols/2);
  x.scale+=start;
  x.block_scale+=std::size_t(start)*sizeof(std::uint32_t);
  x.rows=n;
  return x;
}
__global__ void batch_gather_experts(const B* head,const std::int32_t* tok,const ExpertRows* jobs,B* input,int chunk,int d){
  const int j=int(blockIdx.y),n=jobs[j].n;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<std::size_t(n)*d;i+=std::size_t(gridDim.x)*blockDim.x)
    input[std::size_t(j)*chunk*d+i]=head[std::size_t(tok[jobs[j].begin+i/d])*d+i%d];
}
__global__ void batch_swiglu7(const B* input,B* act,const ExpertRows* jobs,int chunk,int width){
  const int j=int(blockIdx.y),n=jobs[j].n;
  const B* src=input+std::size_t(j)*chunk*2*width;B* dst=act+std::size_t(j)*chunk*width;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<std::size_t(n)*width;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=i/width,col=i%width;
    const float g=fminf(f(src[r*2*width+col]),7.f),u=fminf(fmaxf(f(src[r*2*width+width+col]),-7.f),7.f);
    dst[i]=b(g*sig(1.702f*g)*(u+1.f));
  }
}
__global__ void batch_scatter_pairs(const B* output,const std::int32_t* pair_dst,const ExpertRows* jobs,B* pairs,int chunk,int d){
  const int j=int(blockIdx.y),n=jobs[j].n;
  const B* src=output+std::size_t(j)*chunk*d;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<std::size_t(n)*d;i+=std::size_t(gridDim.x)*blockDim.x)
    pairs[std::size_t(pair_dst[jobs[j].begin+i/d])*d+i%d]=src[i];
}
__global__ void combine_pair_outputs(const B* pairs,const float* weights,B* routed,int split,int d,int h,int topk,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=i/d,c=i%d;float sum=0.f;
    // Deterministic top-k-slot order, no atomics or cross-expert write races.
    for(int k=0;k<topk;++k)sum+=weights[r*topk+k]*f(pairs[(r*topk+k)*d+c]);
    routed[r*split+h*d+c]=b(sum);
  }
}
__global__ void store_head(const float* acc,B* routed,int split,int d,int h,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)
    routed[(i/d)*split+h*d+i%d]=b(acc[i]);
}
__global__ void add_moe(B* y,const B* shared,const B* specific,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    // Upstream adds shared + specific in BF16 before adding routed.
    y[i]=b(f(y[i])+f(b(f(shared[i])+f(specific[i]))));
  }
}
struct ExpertBank {
  const TensorView* plain{};
  const TensorView* packed{};
  const TensorView* scales{};
  const TensorView* global{};
  int rows{},cols{},experts{};
  const Safetensors* owner{};
  ExpertBank(const Safetensors& ws,const std::string& key,int count,int r,int c):rows(r),cols(c),experts(count),owner(&ws){
    if(ws.has(key)){
      plain=&expect_tensor(ws,key,Dtype::bf16,{count,r,c});
    }else{
      require_nvfp4_meta(ws,key);
      packed=&expect_tensor(ws,key+".weight",Dtype::u8,{count,r,c/2});
      scales=&expect_tensor(ws,key+".weight_scale",Dtype::f8_e4m3,{count,r,c/16});
      global=&expect_tensor(ws,key+".weight_scale_2",Dtype::f32,{count});
    }
  }
  bool quantized()const{return packed!=nullptr;}
  void get_native(std::size_t expert,NativeFp4& dst,PackedScratch& scratch,
                  S s,PinnedUploader* up)const{
    if(!quantized()||expert>=std::size_t(experts))throw std::runtime_error("native FP4 requires NVFP4 expert bank");
    const auto n=size(rows,cols);
    load_native_fp4(reinterpret_cast<const std::uint8_t*>(packed->data)+expert*n/2,
                    reinterpret_cast<const std::uint8_t*>(scales->data)+expert*n/16,
                    read_global(*global,expert),dst,scratch,s,up,owner);
  }
  void get(std::size_t expert,Device<B>& dst,PackedScratch& scratch,S s,PinnedUploader* up)const{
    const auto n=size(rows,cols);
    if(expert>=std::size_t(experts)||dst.n!=n)throw std::runtime_error("magi2 expert slice out of bounds");
    if(plain) stream_weight(dst.get(),reinterpret_cast<const B*>(plain->data)+expert*n,n*sizeof(B),s,up,owner);
    else unpack_nvfp4(reinterpret_cast<const std::uint8_t*>(packed->data)+expert*n/2,
                       reinterpret_cast<const std::uint8_t*>(scales->data)+expert*n/16,
                       read_global(*global,expert),dst.get(),rows,cols,scratch,s,up,owner);
  }
};
// Two separate device weight slots; readiness is recorded on the copy
// stream, consumption on the compute stream. Repack buffers are copy-stream
// private; a slot is never overwritten before its last GEMM has completed.
struct ExpertSlot {
  Device<B> wi,wo;
  NativeFp4 native_gu,native_dw;
  gpu::Event ready,consumed;
  // Immutable slots live in a request-owned allocation. No per-bank events.
  ExpertSlot(int d,int f,std::uint8_t* gu,std::uint8_t* dw)
      : native_gu(2*f,d,gu),native_dw(d,f,dw) {}
  ExpertSlot(int d,int f,bool fp4,bool enabled)
    :wi(enabled&&!fp4?size(2*f,d):0),wo(enabled&&!fp4?size(d,f):0),
     native_gu(2*f,d,fp4&&enabled),native_dw(d,f,fp4&&enabled),
     ready(gpu::Event::create()),consumed(gpu::Event::create()){}
};
// Batched expert DMA: one Tela uploader submission for all requested
// packed gate/up/down slices. Adjacent source spans can be coalesced by
// PinnedUploader::upload_batch, including its mapped-file direct IO path.
struct RepackJob {
  const std::uint32_t* q;const std::uint32_t* sc;
  std::uint32_t* out_q;std::uint32_t* out_sc;float* global;
  int rows,k64;std::size_t words;float gs;
};
__global__ void repack_native_batch(const RepackJob* jobs,int count){
  const int j=int(blockIdx.y);if(j>=count)return;
  const auto job=jobs[j];
  const auto i0=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const auto stride=std::size_t(gridDim.x)*blockDim.x;
  for(std::size_t i=i0;i<job.words;i+=stride){
    const auto v=job.q[i];job.out_q[i]=((v&0xf0f0f0f0u)>>4)|((v&0x0f0f0f0fu)<<4);
  }
  for(std::size_t i=i0;i<std::size_t(job.rows)*job.k64;i+=stride){
    const auto bk=i/job.rows,row=i%job.rows;
    const auto from=(((row/128)*job.k64+bk)*32+row%32)*4+(row%128)/32;
    job.out_sc[i]=job.sc[from];
  }
  if(i0==0)*job.global=job.gs;
}
#include "models/magi2/descriptor_upload.cuh"
struct BatchIo {
  int max_jobs;
  std::size_t q_stride,sc_stride;
  Device<std::uint8_t> q,sc;
  Device<RepackJob> descriptors;
  BatchIo(int batch,int d,int f):max_jobs(2*batch),q_stride(size(2*f,d)/2),
      sc_stride(size(2*f,d)/16),q(product(q_stride,max_jobs)),sc(product(sc_stride,max_jobs)),descriptors(max_jobs){}
  std::uint64_t load(const ExpertBank& gu,const ExpertBank& dw,
                    const std::vector<std::pair<std::size_t,ExpertSlot*>>& fresh,S s,PinnedUploader* uploader,
                    DescriptorUpload& staging){
    if(fresh.empty())return 0;
    std::array<RepackJob,64> list{};
    if(fresh.size()*2>std::size_t(max_jobs)||descriptors.n>list.size())throw std::runtime_error("magi2 batched IO overflow");
    std::vector<DevCopy> copies;copies.reserve(fresh.size()*4);
    int j=0;std::uint64_t bytes=0;
    // Compact each matrix separately so consecutive expert IDs are contiguous
    // on both sides of the transfer. Never read an inactive bank across a gap.
    auto enqueue=[&](const ExpertBank& bank,NativeFp4 ExpertSlot::*member){
      const auto n=size(bank.rows,bank.cols);
      if(!bank.quantized()||n/2>q_stride||n/16>sc_stride)
        throw std::runtime_error("invalid batched NVFP4 bank");
      auto* q_base=q.get()+std::size_t(j)*q_stride;
      auto* sc_base=sc.get()+std::size_t(j)*sc_stride;
      for(std::size_t i=0;i<fresh.size();){
        const auto first=fresh[i].first;
        std::size_t end=i+1;
        while(end<fresh.size()&&fresh[end].first==first+(end-i))++end;
        const auto count=end-i;
        if(first>=std::size_t(bank.experts)||count>std::size_t(bank.experts)-first)
          throw std::runtime_error("invalid batched NVFP4 expert span");
        copies.push_back({q_base+i*(n/2),bank.owner->slice(bank.packed->data+first*(n/2),count*(n/2))});
        copies.push_back({sc_base+i*(n/16),bank.owner->slice(bank.scales->data+first*(n/16),count*(n/16))});
        for(;i<end;++i){
          auto& dst=fresh[i].second->*member;
          list[j++]={reinterpret_cast<const std::uint32_t*>(q_base+i*(n/2)),
            reinterpret_cast<const std::uint32_t*>(sc_base+i*(n/16)),
            static_cast<std::uint32_t*>(dst.w.codes),reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(dst.w.block_scale)),
            dst.w.scale,bank.rows,bank.cols/64,n/8,read_global(*bank.global,fresh[i].first)};
        }
        bytes+=count*(n/2+n/16);
      }
    };
    enqueue(gu,&ExpertSlot::native_gu);
    enqueue(dw,&ExpertSlot::native_dw);
    if(uploader)uploader->upload_batch(copies,s);
    else for(const auto& c:copies)CUDA_CHECK(cudaMemcpyAsync(c.dst_dev,c.src.ptr(),c.src.bytes,cudaMemcpyHostToDevice,s));
    staging.copy(descriptors,list.data(),s);
    repack_native_batch<<<dim3(grids(q_stride/4),unsigned(j)),k_threads,0,s>>>(descriptors.get(),j);launch_check();
    return bytes;
  }
};
// Stable packed residency across denoising steps. Give each MoE layer a
// cache quota and admit its most-used experts first. A scan-order LRU or a
// prefix-only cache is pathological for this model larger than device RAM.
// The reserve is a guard rather than a guarantee against later OOMs.
struct NativeCache {
  DenseCache dense;
  std::uint64_t capacity{},reserve{},used{},hits{},misses{},quota{},dma_bytes{},dma_batches{};
  os::AsyncPrefaulter host_reader;
  Device<std::uint8_t> resident_storage;
  Device<B> grouped_output;
  std::unordered_map<int,std::vector<ExpertSlot>> resident_layers;
  int planned_group=0;
  bool planned_prefetch=false;

  std::unordered_map<int,std::uint64_t> layer_used;
  Groups sequence_groups;
  std::vector<std::uint32_t> sequence_perm_host;
  Device<std::uint32_t> sequence_perm;
  Device<float2> sequence_rope;
  Device<B> text_state;
  void reset_sequence(){
    sequence_groups=Groups{};sequence_perm_host.clear();
    sequence_perm=Device<std::uint32_t>();sequence_rope=Device<float2>();text_state=Device<B>();
  }

  // Keep pinned upload ring, workers and copy stream for the entire request.
  // Recreating two 64 MiB pinned buffers and worker pool 576 times is costly.
  gpu::Stream copy_stream;
  DescriptorUpload staging;
  std::unique_ptr<PinnedUploader> uploader;
  std::unique_ptr<BatchIo> batch_io;
  void ensure_uploader(){
    if(!uploader){
      copy_stream=gpu::Stream::create(true,true);
      uploader=std::make_unique<PinnedUploader>("magi2_experts");
    }
  }
  std::unordered_map<std::uint64_t,std::unique_ptr<ExpertSlot>> entries;
  NativeCache(std::uint64_t cap,std::uint64_t res,std::size_t layers):capacity(cap),reserve(res),quota(layers?cap/layers:0){}
  std::uint64_t bank_bytes(int d,int fdim)const{
    return std::uint64_t(linear::nvfp4::weight_bytes(2*fdim,d,false))
           +linear::nvfp4::weight_bytes(d,fdim,false);
  }
  // Adapt Tela's Roofline ring planner to streamed groups of sparse expert
  // banks rather than dense whole layers. Assumed rates are explicit tuning
  // inputs. Choose a group size and ring residency within available VRAM.
  void plan_streaming(int max_group,int chunk,int d,int fdim,int rows,int topk,int experts_per_head,
                      int total_experts,std::size_t moe_layers,double pcie,double tflops){
    if(planned_group)return;
    if(max_group<2||max_group>32||!std::isfinite(pcie)||pcie<=0||
       !std::isfinite(tflops)||tflops<=0||!moe_layers)throw std::runtime_error("invalid magi2 roofline assumptions");
    const auto free=::tela::cuda::device_vram_info().free_bytes;
    const std::size_t avail=free>reserve?free-reserve:0;
    const auto bank=std::size_t(bank_bytes(d,fdim));
    const auto raw=std::size_t(2)*size(2*fdim,d)*9/16;
    const auto activation=std::size_t(chunk)*(2*d+3*fdim)*sizeof(B)
           +std::max(linear::nvfp4::coded_bytes(linear::Input::plain,chunk,d),
                     linear::nvfp4::coded_bytes(linear::Input::plain,chunk,fdim));
    const auto expert_count=std::size_t(total_experts)*moe_layers;
    const double tokens=double(rows)*topk/experts_per_head;
    double best=std::numeric_limits<double>::infinity(),chosen_dma=0,chosen_compute=0;
    std::uint64_t cap=capacity;
    std::vector<int> candidates{2,4,8,16,32,max_group};
    std::sort(candidates.begin(),candidates.end());candidates.erase(std::unique(candidates.begin(),candidates.end()),candidates.end());
    for(const int g:candidates){
      if(g>max_group)continue;
      const auto fixed=std::size_t(g)*(raw+activation);
      if(fixed>=avail)continue;
      const auto slot=std::size_t(g)*bank;
      const auto groups=(expert_count+g-1)/g;
      std::vector<std::size_t> layers(groups,slot);
      if(expert_count%g)layers.back()=(expert_count%g)*bank;
      const auto budget=std::min<std::size_t>(avail-fixed,std::size_t(capacity)+2*slot);
      if(budget<slot)continue;
      const double dma=double(slot)/(pcie*1e6);
      const double compute=double(g)*tokens*(6.0*d*fdim)/(tflops*1e9);
      const auto plan=vram::pick_ring_plan(budget,layers,slot,pcie,compute);
      const bool overlap=plan.ring_slots==2;
      const auto resident=std::min<std::uint64_t>(capacity,std::uint64_t(plan.resident_layers)*slot);
      const double resident_groups=std::min(double(groups),double(resident)/slot);
      // Account for independent quantization, gather/scatter and host dispatch
      // overhead heuristically. Not a measured latency prediction.
      const double score=resident_groups*compute+(double(groups)-resident_groups)*
         (overlap?std::max(dma,compute):dma+compute)+double(groups)*0.015;
      if(score<best){best=score;planned_group=g;planned_prefetch=overlap;cap=resident;chosen_dma=dma;chosen_compute=compute;}
    }
    if(!planned_group){planned_group=1;planned_prefetch=false;cap=0;}
    if(!used){capacity=cap;quota=moe_layers?cap/moe_layers:0;}
    std::fprintf(stderr,"magi2 roofline estimates: group=%d, copy slots=%d, cache cap=%.2f GiB, predicted group DMA=%.3f ms compute=%.3f ms (assumptions %.1f GB/s, %.1f TFLOP/s)\n",
      planned_group,planned_prefetch?2:1,double(capacity)/(1ull<<30),chosen_dma,chosen_compute,pcie,tflops);
  }
  std::vector<bool> select(int layer,const std::vector<std::int32_t>& counts,int d,int fdim){
    std::vector<bool> admission(counts.size(),false);
    if(!capacity)return admission;
    const auto need=bank_bytes(d,fdim);
    const auto used_here=layer_used[layer];
    if(!need||used_here>=quota||used>=capacity)return admission;
    const auto free=::tela::cuda::device_vram_info().free_bytes;
    if(free<=reserve)return admission;
    const auto room=std::min({quota-used_here,capacity-used,std::uint64_t(free)-reserve});
    std::vector<std::size_t> candidates;
    for(std::size_t i=0;i<counts.size();++i){
      const auto key=(std::uint64_t(layer)<<32)|i;
      if(counts[i]>0&&!entries.contains(key))candidates.push_back(i);
    }
    std::stable_sort(candidates.begin(),candidates.end(),[&](auto x,auto y){return counts[x]>counts[y];});
    const auto num=std::min<std::uint64_t>(candidates.size(),room/need);
    for(std::size_t i=0;i<num;++i)admission[candidates[i]]=true;
    return admission;
  }
  ExpertSlot* lookup(int layer,std::size_t bank,int d,int fdim,bool admit,bool& fresh){
    fresh=false;
    if(!capacity)return nullptr;
    if(layer<0 || bank>std::numeric_limits<std::uint32_t>::max())throw std::runtime_error("magi2 cache key overflow");
    const std::uint64_t key=(std::uint64_t(layer)<<32)|bank;
    if(const auto it=entries.find(key);it!=entries.end()){++hits;return it->second.get();}
    ++misses;
    const auto need=bank_bytes(d,fdim);
    const auto used_here=layer_used[layer];
    if(!admit||used>capacity||need>capacity-used||used_here>quota||need>quota-used_here)return nullptr;
    const auto free=::tela::cuda::device_vram_info().free_bytes;
    if(free<=reserve||need>free-reserve)return nullptr;
    auto slot=std::make_unique<ExpertSlot>(d,fdim,true,true);
    auto* ptr=slot.get();
    entries.emplace(key,std::move(slot));
    used+=need;layer_used[layer]+=need;fresh=true;
    return ptr;
  }
};
#include "models/magi2/resident_impl.cuh"
#include "models/magi2/attention_prefetch.cuh"
void routed_experts(const ArchConfig& a,const Safetensors& ws,const std::string& p,
                    const B* split,B* routed,int rows,int chunk,bool native_fp4,bool prefetch,int batch_size,int layer,
                    NativeCache* cache,const ForwardOptions& opts,S s,std::span<ExpertSlot> staged){
  const int e=a.experts_per_head, heads=a.expert_heads,d=a.expert_input_width(),
    fdim=a.expert_width,total=a.expert_count(),mid=a.split_width,k=a.top_k;
  const ExpertBank gu(ws,p+"W_gate_up",total,2*fdim,d);
  const ExpertBank dw(ws,p+"W_down",total,d,fdim);
  const auto& rw=expect_tensor(ws,p+"router.weight",Dtype::f32,{total,d});
  const auto& rb=expect_tensor(ws,p+"router.expert_bias",Dtype::f32,{total});
  auto* rw_src=reinterpret_cast<const float*>(rw.data);
  auto* rb_src=reinterpret_cast<const float*>(rb.data);
  if(native_fp4 && (!gu.quantized()||!dw.quantized()||!linear::device_has_fp4()))
    throw std::runtime_error("magi2 --native-fp4 requires Blackwell and packed NVFP4 expert banks");
  if(batch_size<1||batch_size>32||(batch_size>1&&!native_fp4))
    throw std::runtime_error("magi2 grouped experts requires native FP4 and group size 1..32");
  if(opts.roofline_streaming){
    if(!native_fp4||!cache)throw std::runtime_error("magi2 roofline streaming requires native FP4 and a request cache");
    cache->plan_streaming(batch_size,chunk,d,fdim,rows,k,e,total,a.moe_layers.size(),
                          opts.assumed_pcie_gbps,opts.assumed_fp4_tflops);
    batch_size=cache->planned_group;prefetch=cache->planned_prefetch;
  }
  ExpertSlot* resident_slots=nullptr;
  if(opts.layer_cache){
    if(!cache)throw std::logic_error("magi2 resident weights require a request cache");
    const auto it=cache->resident_layers.find(layer);
    if(it!=cache->resident_layers.end()){
      resident_slots=it->second.data();
      prefetch=false; // No copies, overwrites or event dependencies for immutable weights.
    }
  }
  const auto gu_elems=size(2*fdim,d),dw_elems=size(d,fdim),max_elems=std::max(gu_elems,dw_elems);
  bool fused=opts.fused_expert_io&&batch_size>1;
  B* pair_output=cache?cache->grouped_output.get():nullptr;
  if(pair_output&&cache->grouped_output.n<product(size(rows,k),d))
    throw std::runtime_error("magi2 grouped output workspace too small");
  if(fused&&!pair_output){
    const auto free=::tela::cuda::device_vram_info().free_bytes;
    const auto bytes=product(product(size(rows,k),d),sizeof(B));
    if(free<=opts.cache_reserve_bytes||bytes>free-opts.cache_reserve_bytes)fused=false;
  }
  Device<B> transient_output(fused&&!pair_output?product(size(rows,k),d):0);
  if(!pair_output)pair_output=transient_output.get();
  if(opts.group_quant && (!fused || chunk%4 || d%64 || fdim%64))
    throw std::runtime_error("magi2 group quantization requires active fused IO, enough VRAM and chunk divisible by four");
  const bool direct_codes = opts.group_quant && d == linear::nvfp4::k_gather_cols &&
                            fdim == linear::nvfp4::k_swiglu7_cols;
  Device<ExpertRows> row_jobs(fused?batch_size:0);
  Device<int2> packed_map(opts.group_quant?size(chunk,batch_size):0);
  using Pair = __nv_bfloat162;
  Device<B> head(size(rows,d)),
            inputs(direct_codes?0:product(size(chunk,d),batch_size)),tmp(product(size(chunk,2*fdim),batch_size)),
            activated(direct_codes?0:product(size(chunk,fdim),batch_size)),outputs(product(size(chunk,d),batch_size));
  Device<float> hf(size(rows,d)),logits(size(rows,e)),router(size(e,d)),bias(e),acc(fused?0:size(rows,d)),
                prob(product(size(rows,k),heads));
  Device<std::int32_t> ids(size(rows,k)),all_counts(size(heads,e));
  kernels::moe::Shape shape{};shape.hidden=d;shape.inter=fdim;shape.experts=e;shape.top_k=k;
  shape.fmt=kernels::moe::Format::bf16;
  const auto route_stride=kernels::moe::route_bytes(rows,shape);
  Device<std::uint8_t> route_storage(product(route_stride,heads));
  std::vector<kernels::moe::RouteWork> routes;
  for(int h=0;h<heads;++h)routes.push_back(kernels::moe::bind_route_work(
      route_storage.get()+route_stride*h,route_stride,rows,shape));
  PackedScratch packed(batch_size==1&&(gu.quantized()||dw.quantized())?max_elems:0);
  ExpertSlot slot0(d,fdim,native_fp4,batch_size==1),slot1(d,fdim,native_fp4,batch_size==1&&prefetch);
  ExpertSlot* slots[2]{&slot0,&slot1};
  std::vector<std::unique_ptr<ExpertSlot>> grouped_slots;
  std::optional<PackedBanks> group_ring;
  if(batch_size>1&&!resident_slots){
    if(opts.layer_cache&&prefetch)group_ring.emplace(a,*cache,2*batch_size);
    else for(int i=0;i<batch_size*(prefetch?2:1);++i)
      grouped_slots.push_back(std::make_unique<ExpertSlot>(d,fdim,true,true));
  }
  std::vector<bool> grouped_used(grouped_slots.size(),false);
  Device<ExpertGemm> job_device(batch_size>1?1:0);
  S copy_stream=nullptr;
  PinnedUploader* uploader=nullptr;
  if(prefetch||opts.roofline_streaming){
    if(!cache)throw std::runtime_error("magi2 prefetch requires request context");
    cache->ensure_uploader();
    copy_stream=cache->copy_stream.get();uploader=cache->uploader.get();
  }
  const auto act_per_expert=native_fp4?std::max(
      linear::nvfp4::coded_bytes(linear::Input::plain,chunk,d),
      linear::nvfp4::coded_bytes(linear::Input::plain,chunk,fdim)):0;
  const auto act_stride=(act_per_expert+255)&~std::size_t(255);
  Device<std::uint8_t> act_codes(product(act_stride,batch_size));
  if(batch_size>1){
    if(!cache)throw std::runtime_error("magi2 batch streaming requires request context");
    if(!resident_slots&&(!cache->batch_io||cache->batch_io->max_jobs<2*batch_size))
      cache->batch_io=std::make_unique<BatchIo>(batch_size,d,fdim);
  }
  auto guard=tela::ScopeGuard([&]{
    if(uploader)uploader->drain();
    if(prefetch)gpu::drain_teardown(copy_stream);
    gpu::drain_teardown(s);
    if(cache)cache->staging.reset();
  });
  // Keep route assignments and scores on device, with one small host
  // transfer of all head/expert counts per layer for streamed weights.
  // Tela's route builder groups pair_token/pair_dst by ascending expert.
  const auto pairs=size(rows,k);
  for(int h=0;h<heads;++h){
    gather_head<<<grids(head.n),k_threads,0,s>>>(split,head.get(),mid,d,h,head.n);launch_check();
    convert(head.get(),hf.get(),hf.n,s);
    router.copy(rw_src+size(h*e,d),s);bias.copy(rb_src+std::size_t(h)*e,s);
    gemm(hf.get(),router.get(),logits.get(),rows,e,d,s);
    kernels::moe::topk(logits.get(),bias.get(),rows,ids.get(),prob.get()+h*pairs,nullptr,s,shape,a.route_scale);
    kernels::moe::route(ids.get(),rows,routes[h],s);
    CUDA_CHECK(cudaMemcpyAsync(all_counts.get()+size(h,e),routes[h].counts,
                             e*sizeof(std::int32_t),cudaMemcpyDeviceToDevice,s));
  }
  std::vector<std::int32_t> host_counts(all_counts.n);
  CUDA_CHECK(cudaMemcpyAsync(host_counts.data(),all_counts.get(),all_counts.n*sizeof(std::int32_t),cudaMemcpyDeviceToHost,s));
  CUDA_CHECK(cudaStreamSynchronize(s)); // one host schedule boundary for all heads
  const auto admission=(native_fp4&&cache&&!opts.layer_cache)?
      cache->select(layer,host_counts,d,fdim):std::vector<bool>{};
  bool slot_used[2]{false,false};
  for(int h=0;h<heads;++h){
    gather_head<<<grids(head.n),k_threads,0,s>>>(split,head.get(),mid,d,h,head.n);launch_check();
    acc.zero(s);
    const auto& route=routes[h];
    std::vector<std::size_t> offsets(e+1,0);
    std::vector<int> active;
    for(int expert=0;expert<e;++expert){
      const auto count=host_counts[size(h,e)+expert];
      if(count<0||std::size_t(count)>pairs-offsets[expert])throw std::runtime_error("magi2 invalid GPU route count");
      offsets[expert+1]=offsets[expert]+std::size_t(count);
      if(count)active.push_back(expert);
    }
    if(offsets.back()!=pairs)throw std::runtime_error("magi2 GPU route lost assignments");
    if(batch_size>1){
      std::size_t batch_no=0;
      for(std::size_t base=0;base<active.size();base+=batch_size,++batch_no){
        const int count=int(std::min<std::size_t>(batch_size,active.size()-base));
        std::vector<ExpertSlot*> batch(count);
        S target=prefetch?copy_stream:s;
        // One fence per streamed group.
        const auto ring=prefetch?batch_no%2:0;
        auto* fence=opts.layer_cache&&prefetch?slots[ring]:nullptr;
        if(fence&&slot_used[ring])fence->consumed.wait_on(target);
        std::array<ExpertSpan,32> spans{};
        std::vector<std::pair<std::size_t,ExpertSlot*>> fresh_bank;
        fresh_bank.reserve(count);
        for(int j=0;j<count;++j){
          const int expert=active[base+j];const auto bank=std::size_t(h)*e+expert;
          bool fresh=false;
          ExpertSlot* slot=nullptr;
          if(resident_slots){
            slot=resident_slots+bank;
            ++cache->hits;
          }else if(opts.layer_cache){
            ++cache->misses;
            if(bank<staged.size())slot=&staged[bank];
          }
          else slot=cache->lookup(layer,bank,d,fdim,admission[bank],fresh);
          if(!slot){
            const auto ix=ring*batch_size+j;
            if(group_ring)slot=&group_ring->slots[ix];
            else{
              slot=grouped_slots[ix].get();
              if(prefetch&&grouped_used[ix])slot->consumed.wait_on(target);
              grouped_used[ix]=true;
            }
            fresh=true;
          }
          batch[j]=slot;
          if(fresh)fresh_bank.push_back({bank,slot});
          spans[j]={offsets[expert],offsets[expert+1]};
        }
        const auto bytes=fresh_bank.empty()?0:cache->batch_io->load(gu,dw,fresh_bank,target,uploader,cache->staging);
        cache->dma_bytes+=bytes;if(bytes)++cache->dma_batches;
        if(fence){
          fence->ready.record(target);
          fence->ready.wait_on(s);
        }else{
          for(const auto& [bank,slot]:fresh_bank){(void)bank;slot->ready.record(target);}
          if(prefetch)for(auto* slot:batch)slot->ready.wait_on(s);
        }
        // All jobs in a round run in one up and one down CTA schedule.
        // Each expert retains independent scale and input quantization.
        for(;;){
          std::array<ExpertRows,32> round{};
          const int packed_rows=next_expert_round({spans.data(),std::size_t(count)},
              {round.data(),std::size_t(batch_size)},chunk,opts.group_quant);
          if(!packed_rows)break;
          if(fused){
            cache->staging.copy(row_jobs,round.data(),s);
            if(opts.group_quant){
              map_expert_rows<<<count,k_threads,0,s>>>(row_jobs.get(),route.pair_token,route.pair_dst,
                  packed_map.get());
              launch_check();
              if(!direct_codes)move_expert_rows<false><<<std::min(65535,packed_rows),k_threads,0,s>>>(
                  reinterpret_cast<const Pair*>(head.get()),reinterpret_cast<Pair*>(inputs.get()),
                  packed_map.get(),packed_rows,d/2);
            }else batch_gather_experts<<<dim3(grids(size(chunk,d)),count),k_threads,0,s>>>(head.get(),
                  route.pair_token,row_jobs.get(),inputs.get(),chunk,d);
            launch_check();
          }
          auto launch=[&](bool down){
            ExpertGemm desc{};
            int jobs=0,tiles=0;
            linear::Coded packed_group{};
            if(direct_codes){
              using linear::nvfp4::ExpertInput;
              packed_group=linear::nvfp4::quantize_expert_rows(
                  down?ExpertInput::swiglu7:ExpertInput::gather,down?tmp.get():head.get(),
                  packed_map.get(),packed_rows,act_codes.get(),s);
            }else if(opts.group_quant){
              packed_group=linear::nvfp4::quantize(linear::Input::plain,down?activated.get():inputs.get(),
                  packed_rows,down?fdim:d,act_codes.get(),s);
            }
            for(int j=0;j<count;++j){
              const auto& [begin,n,first,padded]=round[j];
              if(!n)continue;
              const int kcols=down?fdim:d,ncols=down?d:2*fdim;
              B* x=nullptr;
              if(!opts.group_quant)x=down?activated.get()+size(first,fdim):inputs.get()+size(first,d);
              B* y=down?outputs.get()+size(first,d):tmp.get()+size(first,2*fdim);
              if(!down&&!fused){
                const auto elements=size(n,d);
                gather_expert<<<grids(elements),k_threads,0,s>>>(head.get(),route.pair_token+begin,x,d,elements);launch_check();
              }
              auto coded=opts.group_quant?coded_rows(packed_group,first,n):
                  linear::nvfp4::quantize(linear::Input::plain,x,n,kcols,
                      act_codes.get()+act_stride*j,s,0,nullptr,linear::Path::base);
              const auto& weight=down?batch[j]->native_dw.w:batch[j]->native_gu.w;
              desc.jobs[jobs]={coded,weight,y};
              desc.tile_offsets[jobs]=tiles;
              tiles+=((n+127)/128)*((ncols+255)/256);
              ++jobs;
            }
            desc.tile_offsets[jobs]=tiles;
            cache->staging.copy(job_device,&desc,s,offsetof(ExpertGemm,jobs)+jobs*sizeof(desc.jobs[0]));
            linear::nvfp4::grouped_multiply(job_device.get()->jobs,job_device.get()->tile_offsets,jobs,tiles,s);
          };
          launch(false);
          if(opts.group_quant){
            if(!direct_codes)packed_swiglu7<<<std::min(65535,packed_rows),k_threads,0,s>>>(
                reinterpret_cast<const Pair*>(tmp.get()),reinterpret_cast<Pair*>(activated.get()),
                packed_map.get(),packed_rows,fdim/2);launch_check();
          }else if(fused){
            batch_swiglu7<<<dim3(grids(size(chunk,fdim)),count),k_threads,0,s>>>(tmp.get(),activated.get(),
                         row_jobs.get(),chunk,fdim);launch_check();
          }else for(int j=0;j<count;++j)if(round[j].n)swiglu(tmp.get()+size(j*chunk,2*fdim),
                     activated.get()+size(j*chunk,fdim),round[j].n,fdim,s);
          launch(true);
          if(opts.group_quant){
            move_expert_rows<true><<<std::min(65535,packed_rows),k_threads,0,s>>>(
                reinterpret_cast<const Pair*>(outputs.get()),reinterpret_cast<Pair*>(pair_output),
                packed_map.get(),packed_rows,d/2);launch_check();
          }else if(fused){
            batch_scatter_pairs<<<dim3(grids(size(chunk,d)),count),k_threads,0,s>>>(outputs.get(),
                 route.pair_dst,row_jobs.get(),pair_output,chunk,d);launch_check();
          }else for(int j=0;j<count;++j)if(round[j].n){
            const auto begin=round[j].begin;const auto n_d=size(round[j].n,d);
            scatter_expert<<<grids(n_d),k_threads,0,s>>>(acc.get(),outputs.get()+size(j*chunk,d),
                    route.pair_token+begin,route.pair_dst+begin,prob.get()+h*pairs,d,n_d);launch_check();
          }
        }
        if(fence){
          fence->consumed.record(s);
          slot_used[ring]=true;
        }else if(prefetch)for(auto* slot:batch)slot->consumed.record(s);
      }
      if(fused)combine_pair_outputs<<<grids(head.n),k_threads,0,s>>>(pair_output,prob.get()+h*pairs,routed,mid,d,h,k,head.n);
      else store_head<<<grids(acc.n),k_threads,0,s>>>(acc.get(),routed,mid,d,h,acc.n);
      launch_check();
      continue;
    }
    std::vector<ExpertSlot*> plan(active.size(),nullptr);
    std::vector<bool> resident(active.size(),false);
    auto load=[&](std::size_t i,S target){
      const auto bank=std::size_t(h)*e+active[i];
      bool fresh=false;
      ExpertSlot* candidate=(native_fp4&&cache)?cache->lookup(layer,bank,d,fdim,admission[bank],fresh):nullptr;
      if(candidate){
        plan[i]=candidate;resident[i]=true;
        if(!fresh)return; // packed weights and recorded readiness already exist
      }else{
        const auto ix=prefetch?i%2:0;
        plan[i]=slots[ix];
        if(prefetch&&slot_used[ix])plan[i]->consumed.wait_on(target);
        slot_used[ix]=true;
      }
      auto& slot=*plan[i];
      if(cache){cache->dma_bytes+=(native_fp4?((gu_elems+dw_elems)*9/16):(gu.quantized()?gu_elems*9/16:gu_elems*2)+(dw.quantized()?dw_elems*9/16:dw_elems*2));++cache->dma_batches;}
      if(native_fp4){gu.get_native(bank,slot.native_gu,packed,target,uploader);
                     dw.get_native(bank,slot.native_dw,packed,target,uploader);}
      else {gu.get(bank,slot.wi,packed,target,uploader);dw.get(bank,slot.wo,packed,target,uploader);}
      if(prefetch||resident[i])slot.ready.record(target);
    };
    if(prefetch&&!active.empty())load(0,copy_stream);
    for(std::size_t j=0;j<active.size();++j){
      const int expert=active[j]; const auto start=offsets[expert],end=offsets[expert+1];
      if(!prefetch)load(j,s);
      auto& slot=*plan[j];
      if(prefetch||resident[j])slot.ready.wait_on(s);
      if(prefetch&&j+1<active.size())load(j+1,copy_stream);
      for(std::size_t i=start;i<end;i+=std::size_t(chunk)){
        const int n=int(std::min<std::size_t>(chunk,end-i));const auto n_d=size(n,d);
        gather_expert<<<grids(n_d),k_threads,0,s>>>(head.get(),route.pair_token+i,inputs.get(),d,n_d);launch_check();
        if(native_fp4)gemm_native_fp4(inputs.get(),slot.native_gu,tmp.get(),n,act_codes,s);
        else gemm(inputs.get(),slot.wi.get(),tmp.get(),n,2*fdim,d,s);
        // Keep MAGI-2-specific clamped SwiGLU7, not Tela's generic SwiGLU epilogue.
        swiglu(tmp.get(),activated.get(),n,fdim,s);
        if(native_fp4)gemm_native_fp4(activated.get(),slot.native_dw,outputs.get(),n,act_codes,s);
        else gemm(activated.get(),slot.wo.get(),outputs.get(),n,d,fdim,s);
        scatter_expert<<<grids(n_d),k_threads,0,s>>>(acc.get(),outputs.get(),route.pair_token+i,
                                                    route.pair_dst+i,prob.get()+h*pairs,d,n_d);launch_check();
      }
      if(prefetch)slot.consumed.record(s);
    }
    store_head<<<grids(acc.n),k_threads,0,s>>>(acc.get(),routed,mid,d,h,acc.n);launch_check();
    // Head gathers, accumulation and stores are ordered by the compute stream.
    // Reusing either streamed slot waits on its last consumption across heads.
  }
}
void moe_layer(const ArchConfig& a,const Safetensors& ws,const std::string& p,const Groups& g,
               const B* h,B* y,int chunk,int expert_chunk,bool native_fp4,bool native_dense,bool prefetch,int group_size,
               int layer,NativeCache* cache,const ForwardOptions& opts,S s,std::span<ExpertSlot> staged){
  const int c=a.hidden,mid=a.split_width,rows=g.rows;
  Device<B> x(size(rows,c));
  // Unlike the ordinary layer norm, MoE always has separate per-modality weights.
  group_rms(ws,p+"pre_norm.weight",g,3,h,x.get(),c,s);
  {
    Device<B> split(size(rows,mid)),routed(size(rows,mid));
    group_linear(ws,p+"split_linear.weight",g,1,x.get(),split.get(),c,mid,s,native_dense,chunk);
    routed_experts(a,ws,p+"moe_mlp.",split.get(),routed.get(),rows,expert_chunk,native_fp4,prefetch,group_size,layer,cache,opts,s,staged);
    group_linear(ws,p+"merge_linear.weight",g,1,routed.get(),y,mid,c,s,native_dense,chunk);
  }
  Device<B> shared(size(rows,c)),specific(size(rows,c));
  group_mlp(ws,p+"shared_gate_up_proj.weight",p+"shared_down_proj.weight",g,1,x.get(),shared.get(),
            c,a.shared_width,chunk,native_dense,s);
  group_mlp(ws,p+"modality_gate_up_proj.weight",p+"modality_down_proj.weight",g,3,x.get(),specific.get(),
            c,a.modality_width,chunk,native_dense,s);
  add_moe<<<grids(shared.n),k_threads,0,s>>>(y,shared.get(),specific.get(),shared.n);launch_check();
}

__global__ void gather_latents(const float* src,float* dst,const std::uint32_t* perm,
                               int src_width,int in,std::size_t total){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<total;i+=std::size_t(gridDim.x)*blockDim.x)
    dst[i]=src[std::size_t(perm[i/in])*src_width+i%in];
}
__global__ void embed_time(const float* y,B* out,const float* time,const std::uint32_t* perm,
                           int width,int td,std::size_t total){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<total;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=i/width,j=i%width;
    out[i]=b(j<std::size_t(td)?time[std::size_t(perm[r])*td+j]:y[i]);
  }
}
void pre_embed(const ArchConfig& a,const Safetensors& ws,const ForwardInput& fwd,
               const Groups& g,const std::uint32_t* perm,B* states,int chunk,NativeCache* cache,S s){
  const auto maxc=std::max(a.video_channels,a.audio_channels);
  const int wide=a.hidden*4;
  const int chans[3]{a.video_channels,a.audio_channels,a.text_channels};
  const char* names[3]{"video_embedder","audio_embedder","text_embedder"};
  Device<float> input(size(chunk,std::max(maxc,a.text_channels))),y(size(chunk,wide));
  for(int m=0;m<3;++m){auto r=g.range(3,m);if(!r.count)continue;
    // Text and time-zero conditioning stay constant during the native sampler.
    // This caches only the pre-adapter result, NOT transformer hidden states
    // (which depend on noisy AV tokens at every Euler step).
    if(m==2&&cache->text_state.n){
      if(cache->text_state.n!=size(r.count,wide))throw std::runtime_error("magi2 cached text shape mismatch");
      CUDA_CHECK(cudaMemcpyAsync(states+size(r.start,wide),cache->text_state.get(),
             cache->text_state.n*sizeof(B),cudaMemcpyDeviceToDevice,s));
      continue;
    }
    const auto key=std::string("pre_adapter.")+names[m];
    const int in=chans[m];
    auto w=upload<float>(ws,key+".weight",{wide,in},s);
    auto bias=upload<float>(ws,key+".bias",{wide},s);
    for(int j=0;j<r.count;j+=chunk){const int n=std::min(chunk,r.count-j),off=r.start+j;
      const float* x;
      if(m==2)x=fwd.text+size(j,in); // stable sort preserves relative TEXT order
      else {
        const auto count=size(n,in);
        gather_latents<<<grids(count),k_threads,0,s>>>(fwd.latents,input.get(),perm+off,maxc,in,count);launch_check();
        x=input.get();
      }
      gemm(x,w.get(),y.get(),n,wide,in,s,bias.get());
      const auto count=size(n,wide);
      embed_time<<<grids(count),k_threads,0,s>>>(y.get(),states+size(off,wide),fwd.time_features,
                                                 perm+off,wide,a.time_channel_dim,count);launch_check();
    }
    if(m==2){
      cache->text_state=Device<B>(size(r.count,wide));
      CUDA_CHECK(cudaMemcpyAsync(cache->text_state.get(),states+size(r.start,wide),
          cache->text_state.n*sizeof(B),cudaMemcpyDeviceToDevice,s));
    }
  }
}
__global__ void scatter_latents(const float* src,float* out,const std::uint32_t* perm,
                                int out_width,int maxc,std::size_t total) {
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<total;i+=std::size_t(gridDim.x)*blockDim.x)
    out[std::size_t(perm[i/out_width])*maxc+i%out_width]=src[i];
}
void post_embed(const ArchConfig& a,const Safetensors& ws,const Groups& g,
                  const std::uint32_t* perm,const B* states,float* out,int chunk,S s){
  const int c=std::max(a.video_channels,a.audio_channels),wide=a.hidden*4;
  Device<float> norm(size(chunk,wide)),y(size(chunk,c));
  CUDA_CHECK(cudaMemsetAsync(out,0,size(g.rows,c)*sizeof(float),s));
  for(int m=0;m<2;++m){auto r=g.range(3,m);if(!r.count)continue;
    const auto key=std::string("post_adapter.final_linear_")+(m?"audio":"video")+".weight";
    const int ow=m?a.audio_channels:a.video_channels;
    auto w=upload<float>(ws,key,{ow,wide},s);
    for(int j=0;j<r.count;j+=chunk){const int n=std::min(chunk,r.count-j),off=r.start+j;
      rms(states+size(off,wide),norm.get(),n,wide,nullptr,s);
      gemm(norm.get(),w.get(),y.get(),n,ow,wide,s);
      const auto count=size(n,ow);
      scatter_latents<<<grids(count),k_threads,0,s>>>(y.get(),out,perm+off,ow,c,count);launch_check();
    }
  }
}
#include "models/magi2/liteca_impl.cuh"
} // namespace

static void forward_impl(const ArchConfig& a,const Safetensors& ws,const ForwardInput& in,float* output,
                  cudaStream_t stream,const ForwardOptions& opts,NativeCache* cache,const AttentionTiles* tiles,MagiLiteCa* liteca_cache=nullptr,int step=0) {
  // M1 only supports the published 4-stream, head_dim=128 layout. Refuse
  // unsupported variants rather than silently interpreting a checkpoint wrong.
  if(a.residual_streams!=4 || a.attention_head_dim!=128 || a.hidden>std::numeric_limits<int>::max()/4 ||
     in.rows<=0 || in.valid<=0 || in.valid>in.rows || in.modality.size()!=std::size_t(in.rows) ||
     !in.latents || !in.coords || !in.time_features || !output || opts.row_chunk<=0 || opts.expert_chunk<=0)
    throw std::runtime_error("magi2 forward: invalid or unsupported input");
  if(opts.row_chunk>8192 || opts.expert_chunk>8192)throw std::runtime_error("magi2 forward: chunk exceeds reference limit");
  if((opts.native_dense_fp4||opts.native_experts_fp4||opts.fp4_attention)&&!linear::device_has_fp4())
    throw std::runtime_error("magi2 native FP4 requested on unsupported device");
  const int axes=a.multimodal_rope?4:3,bands=(a.hidden/a.attention_q)/8,pairs=axes*bands;
  if(pairs<=0 || pairs*2>a.attention_head_dim)throw std::runtime_error("magi2 forward: unsupported RoPE width");
  if(!cache->sequence_perm.n){
    const auto order=sort_modalities(in.modality);
    auto& g=cache->sequence_groups;g.rows=in.rows;
    for(int i=0;i<3;++i)g.len[i]=int(order.sizes[i]);
    cache->sequence_perm_host.assign(order.sorted_to_original.begin(),order.sorted_to_original.end());
    cache->sequence_perm=Device<std::uint32_t>(cache->sequence_perm_host.size());
    cache->sequence_perm.copy(cache->sequence_perm_host.data(),stream);
    cache->sequence_rope=Device<float2>(size(in.rows,pairs));
    rope_kernel<<<grids(cache->sequence_rope.n),k_threads,0,stream>>>(in.coords,cache->sequence_rope.get(),
                  in.rows,axes,bands,axes+6,cache->sequence_rope.n);launch_check();
  }
  const auto& groups=cache->sequence_groups;
  if(groups.rows!=in.rows||groups.len[2]&&!in.text)throw std::runtime_error("magi2 forward: sequence mismatch");
  const auto& perm=cache->sequence_perm;
  const auto& rope=cache->sequence_rope;
  Device<B> states(size(in.rows,a.hidden*4));
  pre_embed(a,ws,in,groups,perm.get(),states.get(),opts.row_chunk,cache,stream);
  if(liteca_cache&&liteca_cache->begin(ws,states.get(),groups,output,step,stream)){
    CUDA_CHECK(cudaStreamSynchronize(stream));return;
  }
  Mhc h(in.rows,a.hidden);Device<B> branch(size(in.rows,a.hidden));
  std::optional<AttentionPrefetch> early;
  if(opts.lookahead_heads&&cache->resident_layers.size()<a.moe_layers.size())
    early.emplace(a,opts,*cache);
  for(int layer=0;layer<a.layers;++layer){
    const bool multimodal=std::find(a.multimodal_layers.begin(),a.multimodal_layers.end(),layer)!=a.multimodal_layers.end();
    const bool routed=std::find(a.moe_layers.begin(),a.moe_layers.end(),layer)!=a.moe_layers.end();
    const int ng=multimodal?3:1;const auto prefix="block.layers."+std::to_string(layer)+".";
    mhc_pre(ws,prefix+"mhc_attn.",groups,ng,states.get(),h,a.hidden,opts.row_chunk,stream);
    const bool dense_layer=opts.full_attention_every>0&&layer%opts.full_attention_every==0;
    const bool adaptive=(opts.adaptive_attention||opts.fp4_attention)&&tiles&&!dense_layer&&step>=opts.adaptive_warmup_steps&&
       step<a.inference_steps-opts.adaptive_tail_steps&&in.valid>=opts.adaptive_min_rows;
    std::span<ExpertSlot> staged;
    attention(a,ws,prefix+"attention.",groups,ng,h.x.get(),branch.get(),perm.get(),rope.get(),pairs,
        in.valid,opts.row_chunk,opts.native_dense_fp4,
        dense_layer?nullptr:tiles,adaptive?&opts:nullptr,stream,[&]{
          if(early&&routed&&!cache->resident_layers.contains(layer))
            staged=early->stage(ws,prefix+"mlp.moe_mlp.",stream);
        });
    mhc_post(states.get(),branch.get(),h,in.rows,a.hidden,stream,
        liteca_cache?liteca_cache->record(layer*2):LiteCaRecord{});
    mhc_pre(ws,prefix+"mhc_mlp.",groups,ng,states.get(),h,a.hidden,opts.row_chunk,stream);
    if(routed)moe_layer(a,ws,prefix+"mlp.",groups,h.x.get(),branch.get(),opts.row_chunk,opts.expert_chunk,opts.native_experts_fp4,opts.native_dense_fp4,opts.prefetch_experts,opts.expert_group_size,layer,cache,opts,stream,staged);
    else dense_mlp(a,ws,prefix+"mlp.",groups,ng,h.x.get(),branch.get(),opts.row_chunk,opts.native_dense_fp4,stream,cache->dense,opts);
    mhc_post(states.get(),branch.get(),h,in.rows,a.hidden,stream,
        liteca_cache?liteca_cache->record(layer*2+1):LiteCaRecord{});
    if(opts.verbose){CUDA_CHECK(cudaStreamSynchronize(stream));std::fprintf(stderr,"magi2 layer %d/%d complete\n",layer+1,a.layers);}
  }
  early.reset(); // Release temporary banks before the LiteCa history update.
  if(step==0&&opts.dense_cache_bytes)
    std::fprintf(stderr,"magi2 dense MLP cached %zu matrices, %.2f MiB\n",cache->dense.matrices.size(),double(cache->dense.bytes)/(1<<20));
  post_embed(a,ws,groups,perm.get(),states.get(),output,opts.row_chunk,stream);
  if(liteca_cache){
    if(liteca_cache->rebuild_io()){
      // Post projection consumed all states. Save only active rows, then
      // replay the input adapter with unchanged latents, time and permutation.
      h.x=Device<B>();
      branch=Device<B>();
      liteca_cache->capture_output(states.get(),stream);
      pre_embed(a,ws,in,groups,perm.get(),states.get(),opts.row_chunk,cache,stream);
    }
    liteca_cache->finish(ws,states.get(),output,step,stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}
static void run_forward(const ArchConfig& a,const Safetensors& ws,const ForwardInput& in,float* output,
                        cudaStream_t stream,const ForwardOptions& opts,NativeCache& cache){
  if(opts.spectral_scale)throw std::runtime_error("Spectral Tracing requires prepared AV sequence sampling");
  if(opts.liteca)throw std::runtime_error("LiteCa requires sampling across multiple steps");
  if(opts.start_step||opts.on_step)throw std::runtime_error("step checkpointing requires sampling");
  if(opts.video_window_rows||opts.adaptive_attention||opts.fp4_attention)throw std::runtime_error("sparse attention requires prepared sampling counts");
  stage_resident_layers(a,ws,opts,cache,in.rows);
  forward_impl(a,ws,in,output,stream,opts,&cache,nullptr);
}
void forward_streamed(const ArchConfig& a,const Safetensors& ws,const ForwardInput& in,float* output,
                       cudaStream_t stream,const ForwardOptions& opts){
  NativeCache cache(opts.native_experts_fp4?opts.expert_cache_bytes:0,opts.cache_reserve_bytes,a.moe_layers.size());
  run_forward(a,ws,in,output,stream,opts,cache);
}
namespace {
__global__ void sampling_times(float* time,int valid,int dim,int video_rows,int audio_rows,
                               int locked,float tv,float ta,std::size_t n) {
  const int half=dim/2;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=int(i/dim),d=int(i%dim);
    if(r>=valid){time[i]=0.f;continue;}
    // Static reference and text rows are time zero, not all-zero features.
    const float t=r<video_rows?(r<locked?0.f:tv):r<video_rows+audio_rows?ta:0.f;
    const float angle=1000.f*t*expf(-9.210340371976184f*float(d%half)/half);
    time[i]=d<half?cosf(angle):sinf(angle);
  }
}
__global__ void sampling_step(float* latents,const float* velocity,int video_rows,int audio_rows,int locked,
                              int maxc,int vc,int ac,float delta_v,float delta_a,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=int(i/maxc),c=int(i%maxc);
    if(r<locked)continue;
    if(r<video_rows){if(c<vc)latents[i]-=velocity[i]*delta_v;}
    else if(r<video_rows+audio_rows && c<ac)latents[i]-=velocity[i]*delta_a;
  }
}
float shifted_time(int i,int steps,float shift){
  const float t=1.f-float(i)/float(steps);return shift*t/(1.f+(shift-1.f)*t);
}
// MAGI token-major video [T,H,W,64] -> planar DCT [T*C,H,W].
__global__ void video_to_planes(const float* src,float* dst,int width,int channels,int plane,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto slice=i/plane,pix=i%plane;
    dst[i]=src[((slice/channels)*plane+pix)*width+slice%channels];
  }
}
__global__ void planes_to_video(const float* src,float* dst,int width,int channels,int plane,
                     int locked,float locked_scale,bool write_locked,std::size_t n){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto r=i/width,c=i%width;
    if(r<locked&&!write_locked)continue;
    dst[i]=c<std::size_t(channels)?src[((r/plane)*channels+c)*plane+r%plane]*(r<locked?locked_scale:1.f):0.f;
  }
}
__global__ void spectral_coarse_coords(const float* full,float* coarse,int full_h,int full_w,int h,int w,int dims,
                                        int first,int rows){
  for(int r=int(blockIdx.x)*blockDim.x+threadIdx.x;r<rows;r+=gridDim.x*blockDim.x){
    const int fr=r/(h*w),y=(r/w)%h,x=r%w;
    const float* src=full+std::size_t(fr)*full_h*full_w*dims;
    float* out=coarse+std::size_t(r)*dims;
    for(int j=0;j<dims;++j)out[j]=src[j];
    out[first+1]=float(y);out[first+2]=float(x);
    out[first+4]=float(h);out[first+5]=float(w);
    // Preserve full-grid reference dimensions => RoPE maps coarse spatial
    // positions across the same scene extents, not a cropped field of view.
  }
}
void sample_range(const ArchConfig& a,const Safetensors& ws,const ForwardInput& initial,SampleCounts counts,
                 float* output,S stream,const ForwardOptions& opts,NativeCache& cache,int begin,int end,
                 float first_video_time,bool allow_liteca,bool checkpoints){
  const int width=std::max(a.video_channels,a.audio_channels);
  const auto n=size(initial.rows,width);
  Device<float> vel(n),time(size(initial.rows,a.time_channel_dim));
  ForwardInput current=initial;current.latents=output;current.time_features=time.get();
  ForwardOptions per_layer=opts;per_layer.verbose=false;per_layer.start_step=begin;
  if(!allow_liteca)per_layer.liteca=false;
  AttentionTiles tiles(initial.valid,counts.video_rows,counts.locked_video_rows,
      opts.video_window_rows,opts.video_global_stride_tiles,stream);
  MagiLiteCa lc(a,initial.rows,counts,per_layer);
  for(int i=begin;i<end;++i){
    if(allow_liteca&&opts.liteca_require_skip&&!lc.skips_run&&
       (!lc.enabled||i>=end-opts.liteca_tail))
      throw std::runtime_error("magi2 LiteCa benchmark: no forecast possible, stopping before full tail");
    const float tv=i==begin&&first_video_time>=0.f?first_video_time:shifted_time(i,a.inference_steps,a.video_shift);
    const float ta=shifted_time(i,a.inference_steps,a.audio_shift);
    sampling_times<<<grids(time.n),k_threads,0,stream>>>(time.get(),initial.valid,
      a.time_channel_dim,counts.video_rows,counts.audio_rows,counts.locked_video_rows,tv,ta,time.n);launch_check();
    forward_impl(a,ws,current,vel.get(),stream,per_layer,&cache,
      (opts.video_window_rows||opts.adaptive_attention||opts.fp4_attention)?&tiles:nullptr,per_layer.liteca?&lc:nullptr,i);
    if(per_layer.liteca_hybrid||per_layer.liteca_phase_io)lc.prepare_basis(stream);
    const auto update=size(counts.video_rows+counts.audio_rows,width);
    const float dv=tv-shifted_time(i+1,a.inference_steps,a.video_shift);
    const float da=ta-shifted_time(i+1,a.inference_steps,a.audio_shift);
    sampling_step<<<grids(update),k_threads,0,stream>>>(output,vel.get(),counts.video_rows,
        counts.audio_rows,counts.locked_video_rows,width,a.video_channels,a.audio_channels,dv,da,update);launch_check();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if(checkpoints&&opts.on_step)opts.on_step(i+1,output,n,stream);
    if(opts.verbose){
      std::fprintf(stderr,"magi2 sampler step %d/%d complete (%d rows)\n",i+1,a.inference_steps,initial.rows);
      if(cache.capacity&&!opts.layer_cache)std::fprintf(stderr,"magi2 persistent NVFP4 expert cache: %.3f GiB, %zu banks, hits=%llu misses=%llu\n",
         double(cache.used)/(1ull<<30),cache.entries.size(),(unsigned long long)cache.hits,(unsigned long long)cache.misses);
      if(opts.layer_cache)std::fprintf(stderr,"magi2 resident banks hit=%llu streamed=%llu (cumulative)\n",
         static_cast<unsigned long long>(cache.hits),static_cast<unsigned long long>(cache.misses));
      std::fprintf(stderr,"magi2 packed DMA logical source %.2f GiB, %llu batch submissions (cumulative)\n",
         double(cache.dma_bytes)/(1ull<<30),(unsigned long long)cache.dma_batches);
    }
  }
  if(per_layer.liteca)std::fprintf(stderr,"magi2 LiteCa: %d forecast steps skipped (of %d in fixed layout)\n",lc.skips_run,end-begin);
}

void spectral_coarse_run(const ArchConfig& a,const Safetensors& ws,const ForwardInput& initial,SampleCounts counts,
                         float* full,S stream,const ForwardOptions& opts,NativeCache& cache,int h,int w){
  const int T=opts.grid_t,H=opts.grid_h,W=opts.grid_w,fp=H*W,cp=h*w,vc=a.video_channels;
  const int width=std::max(a.video_channels,a.audio_channels),dims=a.multimodal_rope?10:9;
  const int cv=T*cp,tail=initial.rows-counts.video_rows,coarse_rows=cv+tail;
  const int coarse_valid=initial.valid-counts.video_rows+cv;
  const int cl=counts.locked_video_rows?cp:0;
  const int slices=T*vc;
  const auto full_elems=size(slices,fp),coarse_elems=size(slices,cp);
  Device<float> full_planes(full_elems),eps(full_elems),coarse_planes(coarse_elems),lifted(full_elems);
  Device<std::uint8_t> scratch(spectral::kernels::scratch_bytes(slices,H,W));
  video_to_planes<<<grids(full_elems),k_threads,0,stream>>>(full,full_planes.get(),width,vc,fp,full_elems);launch_check();
  spectral::kernels::init_coarse(full_planes.get(),eps.get(),coarse_planes.get(),scratch.get(),slices,H,W,h,w,stream);
  Device<float> x(size(coarse_rows,width)),coords(size(coarse_rows,dims));
  const float locked_scale=std::sqrt(float(cp)/fp);
  planes_to_video<<<grids(size(cv,width)),k_threads,0,stream>>>(coarse_planes.get(),x.get(),width,vc,cp,cl,
      locked_scale,true,size(cv,width));launch_check();
  spectral_coarse_coords<<<grids(cv),k_threads,0,stream>>>(initial.coords,coords.get(),H,W,h,w,dims,
      a.multimodal_rope?1:0,cv);launch_check();
  if(tail){
    CUDA_CHECK(cudaMemcpyAsync(x.get()+size(cv,width),full+size(counts.video_rows,width),
             size(tail,width)*sizeof(float),cudaMemcpyDeviceToDevice,stream));
    CUDA_CHECK(cudaMemcpyAsync(coords.get()+size(cv,dims),initial.coords+size(counts.video_rows,dims),
             size(tail,dims)*sizeof(float),cudaMemcpyDeviceToDevice,stream));
  }
  std::vector<std::uint8_t> mods(cv,0);
  mods.insert(mods.end(),initial.modality.begin()+counts.video_rows,initial.modality.end());
  ForwardInput coarse{coarse_rows,coarse_valid,x.get(),initial.text,coords.get(),nullptr,mods};
  std::fprintf(stderr,"magi2 spectral: %dx%d -> %dx%d coarse %d steps (%d -> %d sequence rows)\n",
               H,W,h,w,opts.spectral_switch_step,initial.rows,coarse_rows);
  sample_range(a,ws,coarse,{cv,counts.audio_rows,cl},x.get(),stream,opts,cache,0,opts.spectral_switch_step,-1.f,false,false);
  // Lift the live coarse video at t_transition using the original full noise
  // spectrum. Audio is copied verbatim from the coarse denoise trajectory.
  video_to_planes<<<grids(coarse_elems),k_threads,0,stream>>>(x.get(),coarse_planes.get(),width,vc,cp,coarse_elems);launch_check();
  const float t=shifted_time(opts.spectral_switch_step,a.inference_steps,a.video_shift);
  const float kap=float(spectral::kappa(t,spectral::effective_ratio(h,w,H,W)));
  spectral::kernels::expand_and_align(coarse_planes.get(),eps.get(),lifted.get(),scratch.get(),slices,H,W,h,w,H,W,t,kap,stream);
  // Never overwrite the original clean first frame in the full buffer.
  planes_to_video<<<grids(size(counts.video_rows,width)),k_threads,0,stream>>>(lifted.get(),full,width,vc,fp,
      counts.locked_video_rows,1.f,false,size(counts.video_rows,width));launch_check();
  if(tail)CUDA_CHECK(cudaMemcpyAsync(full+size(counts.video_rows,width),x.get()+size(cv,width),
        size(tail,width)*sizeof(float),cudaMemcpyDeviceToDevice,stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cache.reset_sequence(); // only geometry/text/rope state, NOT packed expert cache
  if(opts.on_step)opts.on_step(opts.spectral_switch_step,full,size(initial.rows,width),stream);
}
} // namespace

static void run_sample(const ArchConfig& a,const Safetensors& ws,const ForwardInput& initial,
                       SampleCounts counts,float* output,cudaStream_t stream,const ForwardOptions& opts,
                       NativeCache& cache){
  if(initial.rows<=0||initial.valid<1||initial.valid>initial.rows||
     initial.modality.size()!=std::size_t(initial.rows)||!initial.latents||!output||
     counts.video_rows<=0||counts.audio_rows<0||counts.video_rows>initial.valid||
     counts.audio_rows>initial.valid-counts.video_rows||counts.locked_video_rows<0||
     counts.locked_video_rows>counts.video_rows||a.time_channel_dim<2||a.time_channel_dim%2||
     a.inference_steps<=0||opts.start_step<0||opts.start_step>a.inference_steps)throw std::runtime_error("magi2 sampler: invalid prepared sequence");
  if((opts.adaptive_attention||opts.fp4_attention)&&(opts.video_window_rows||(opts.adaptive_attention&&opts.fp4_attention)||!std::isfinite(opts.adaptive_tau)||opts.adaptive_tau<0.f||
        opts.adaptive_tau>4.f||opts.adaptive_local_tiles<0||opts.adaptive_warmup_steps<0||
        opts.adaptive_tail_steps<1||opts.adaptive_min_rows<64))
    throw std::runtime_error("invalid adaptive attention options or conflicting fixed/local sparse schedule");
  for(int j=0;j<counts.video_rows;++j)if(initial.modality[j]!=0)throw std::runtime_error("generated video rows must be first");
  for(int j=0;j<counts.audio_rows;++j)if(initial.modality[counts.video_rows+j]!=1)
    throw std::runtime_error("generated audio rows must follow video rows");
  const int width=std::max(a.video_channels,a.audio_channels);
  const auto n=size(initial.rows,width);
  if(output!=initial.latents)CUDA_CHECK(cudaMemcpyAsync(output,initial.latents,n*sizeof(float),cudaMemcpyDeviceToDevice,stream));
  if(opts.liteca_require_skip&&(!opts.liteca||opts.liteca_max_skip<=0||opts.start_step>=a.inference_steps))
    throw std::invalid_argument("require-skip needs enabled LiteCa and remaining sampler steps");
  if(opts.liteca_step_clock&&!opts.liteca)
    throw std::invalid_argument("LiteCa step clock requires LiteCa");
  if(opts.liteca_phase_io&&(!opts.liteca||opts.liteca_hybrid||opts.liteca_rank!=1))
    throw std::invalid_argument("LiteCa phase IO requires full rank-1 LiteCa");
  if(opts.liteca_hybrid&&(!opts.liteca||counts.audio_rows<=0||opts.liteca_max_skip>1))
    throw std::invalid_argument("hybrid LiteCa requires generated audio and at most one consecutive skip");
  stage_resident_layers(a,ws,opts,cache,initial.rows);
  int start=opts.start_step;float aligned=-1.f;
  if(opts.spectral_scale!=0.f){
    if(!std::isfinite(opts.spectral_scale)||opts.spectral_scale<0.35f||opts.spectral_scale>=1.f||
       opts.spectral_switch_step<1||opts.spectral_switch_step>a.inference_steps-2||
       opts.grid_t<1||opts.grid_h<2||opts.grid_w<2||
       opts.grid_h>spectral::kernels::k_max_spectral_dim||opts.grid_w>spectral::kernels::k_max_spectral_dim||
       std::int64_t(opts.grid_t)*opts.grid_h*opts.grid_w!=counts.video_rows||
       std::int64_t(opts.grid_t)*a.video_channels>spectral::kernels::k_max_spectral_slices||
       (counts.locked_video_rows!=0&&counts.locked_video_rows!=opts.grid_h*opts.grid_w))
      throw std::runtime_error("magi2 spectral requires valid full T,H,W, scale .35..1, >=2 final full steps, and optional one locked frame");
    const int H=opts.grid_h,W=opts.grid_w;
    const auto hw=spectral::size_for_side(int(std::lround(opts.spectral_scale*std::min(H,W))),H,W,1);
    if(hw.first<2||hw.second<2)throw std::runtime_error("magi2 spectral coarse dimensions below 2");
    if(hw.first==H&&hw.second==W)throw std::runtime_error("magi2 spectral schedule gives no coarse size");
    if(start>0&&start<opts.spectral_switch_step)
      throw std::runtime_error("magi2 spectral cannot resume from coarse checkpoint; restart from full initial noise");
    if(start==0){
      spectral_coarse_run(a,ws,initial,counts,output,stream,opts,cache,hw.first,hw.second);
      start=opts.spectral_switch_step;
    }
    if(start==opts.spectral_switch_step){
      const float t=shifted_time(start,a.inference_steps,a.video_shift);
      aligned=float(spectral::align_timestep(t,spectral::effective_ratio(hw.first,hw.second,H,W)));
      std::fprintf(stderr,"magi2 spectral: full layout, video timestep %.5f -> %.5f, audio clock unchanged\n",t,aligned);
    }
  }
  sample_range(a,ws,initial,counts,output,stream,opts,cache,start,a.inference_steps,aligned,true,true);
}
void sample_streamed(const ArchConfig& a,const Safetensors& ws,const ForwardInput& initial,
                     SampleCounts counts,float* output,cudaStream_t stream,const ForwardOptions& opts){
  NativeCache cache(opts.native_experts_fp4?opts.expert_cache_bytes:0,opts.cache_reserve_bytes,a.moe_layers.size());
  run_sample(a,ws,initial,counts,output,stream,opts,cache);
}

struct ResidentBatch::Impl {
  const ArchConfig& arch;
  const Safetensors& weights;
  cudaStream_t stream;
  const ForwardOptions opts;
  NativeCache cache;
  int device{};
  bool ready = true;
  Impl(const ArchConfig& a,const Safetensors& ws,cudaStream_t s,const ForwardOptions& options)
      : arch(a),weights(ws),stream(s),opts(options),
        cache(opts.expert_cache_bytes,opts.cache_reserve_bytes,a.moe_layers.size()){
    if(!opts.layer_cache||opts.on_step||opts.start_step)
      throw std::invalid_argument("magi2 batches require whole-layer cache without step checkpoints");
    CUDA_CHECK(cudaGetDevice(&device));
  }
  void begin(){
    int current{};
    CUDA_CHECK(cudaGetDevice(&current));
    if(!ready||current!=device)throw std::runtime_error("magi2 batch unavailable or wrong device");
    ready=false;  // A failed load or inference cannot be reused.
    cache.hits=cache.misses=cache.dma_bytes=cache.dma_batches=0;
  }
  void finish(){
    cache.reset_sequence();
    cache.batch_io.reset();
    ready=true;
  }
};
ResidentBatch::ResidentBatch(const ArchConfig& a,const Safetensors& w,cudaStream_t s,const ForwardOptions& o)
    : impl_(std::make_unique<Impl>(a,w,s,o)) {}
ResidentBatch::~ResidentBatch()=default;
void ResidentBatch::forward(const ForwardInput& in,float* output){
  auto& r=*impl_;
  r.begin();
  run_forward(r.arch,r.weights,in,output,r.stream,r.opts,r.cache);
  r.finish();
}
void ResidentBatch::sample(const ForwardInput& in,SampleCounts counts,float* output){
  auto& r=*impl_;
  r.begin();
  run_sample(r.arch,r.weights,in,counts,output,r.stream,r.opts,r.cache);
  r.finish();
}
} // namespace tela::models::magi2
