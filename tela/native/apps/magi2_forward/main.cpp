#include "models/magi2/forward.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace tela;
using namespace tela::models::magi2;
namespace {
struct DevFloat {
  float* p{};
  std::size_t count{};
  explicit DevFloat(std::size_t size):count(size){
    if(size>std::numeric_limits<std::size_t>::max()/sizeof(float))throw std::overflow_error("size overflow");
    if(size)CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p),size*sizeof(float)));
  }
  ~DevFloat(){if(p)(void)cudaFree(p);}
  DevFloat(const DevFloat&)=delete;DevFloat& operator=(const DevFloat&)=delete;
  void from(const TensorView& v,cudaStream_t s){
    if(v.dtype!=Dtype::f32||v.bytes!=count*sizeof(float))throw std::runtime_error("wrong F32 input size");
    if(count)CUDA_CHECK(cudaMemcpyAsync(p,v.data,v.bytes,cudaMemcpyHostToDevice,s));
  }
};
std::size_t mul(int a,int b){
  if(a<0||b<0||(a&&std::size_t(b)>std::numeric_limits<std::size_t>::max()/std::size_t(a)))throw std::overflow_error("shape overflow");
  return std::size_t(a)*std::size_t(b);
}
int integer(const char* raw,const char* name){
  const std::string text(raw);std::size_t used{};const int i=std::stoi(text,&used);
  if(used!=text.size())throw std::runtime_error(std::string("invalid ")+name);
  return i;
}
float real(const char* raw,const char* name){
  const std::string text(raw);std::size_t used{};
  const float v=std::stof(text,&used);
  if(used!=text.size()||!std::isfinite(v))throw std::runtime_error(std::string("invalid ")+name);
  return v;
}
}
int main(int argc,char** argv){
  const int all_args=argc;
  for(int i=5;i<argc;++i)if(std::string(argv[i])=="--next"){argc=i;break;}
  const bool sample=argc>=6 && std::string(argv[5])=="--sample";
  if((!sample&&(argc<5||argc>7))||(sample&&(argc<9||argc>11))){
    std::cerr<<"usage: tela-magi2-forward CONFIG CHECKPOINT_INDEX INPUT.safetensors OUTPUT.safetensors [VALID_ROWS] [DEVICE]\n"
             <<"or: add --sample VIDEO_ROWS AUDIO_ROWS LOCKED_VIDEO_ROWS [VALID_ROWS] [DEVICE]\n"
             <<"repeat with --next INPUT OUTPUT VALID_ROWS for the same model, device and AV layout\n";
    return 2;
  }
  try{
    const int valid_arg=sample?9:5,device_arg=sample?10:6;
    struct Item { const char* src;const char* dst;const char* valid; };
    std::vector<Item> jobs{{argv[3],argv[4],argc>valid_arg?argv[valid_arg]:nullptr}};
    if((all_args-argc)%4)throw std::invalid_argument("expected --next INPUT OUTPUT VALID_ROWS");
    for(int i=argc;i<all_args;i+=4){
      if(std::string(argv[i])!="--next")throw std::invalid_argument("expected --next INPUT OUTPUT VALID_ROWS");
      jobs.push_back({argv[i+1],argv[i+2],argv[i+3]});
    }
    std::set<std::filesystem::path> outputs;
    for(const auto& job:jobs){
      if(std::filesystem::exists(job.dst)||std::filesystem::is_symlink(job.dst)||
         !outputs.insert(std::filesystem::weakly_canonical(std::filesystem::absolute(job.dst))).second)
        throw std::runtime_error("duplicate output or output already exists");
    }
    if(const char* path=std::getenv("TELA_MAGI2_STEP_DIR");jobs.size()>1&&path&&*path)
      throw std::invalid_argument("multi-input mode does not share a checkpoint directory");
    gpu::DeviceGuard device(argc>device_arg?integer(argv[device_arg],"device"):0);
    const auto arch=load_arch(argv[1]);
    Safetensors weights(argv[2]);
    gpu::Stream stream(true,true);const auto s=stream.get();
    const char* fp4_env=std::getenv("TELA_MAGI2_NATIVE_FP4");
    ForwardOptions options;
    options.native_experts_fp4=fp4_env && std::string(fp4_env)=="1";
    const char* dense_env=std::getenv("TELA_MAGI2_DENSE_FP4");
    options.native_dense_fp4=dense_env&&std::string(dense_env)=="1";
    const char* prefetch_env=std::getenv("TELA_MAGI2_PREFETCH");
    options.prefetch_experts=prefetch_env&&std::string(prefetch_env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_VIDEO_WINDOW_ROWS"))options.video_window_rows=integer(env,"video window");
    if(const char* env=std::getenv("TELA_MAGI2_VIDEO_ANCHOR_TILES"))options.video_global_stride_tiles=integer(env,"video anchors");
    if(const char* env=std::getenv("TELA_MAGI2_FULL_ATTENTION_EVERY"))options.full_attention_every=integer(env,"full attention interval");
    if(options.video_window_rows<0||options.video_global_stride_tiles<0||options.full_attention_every<0)
      throw std::runtime_error("attention options must be nonnegative");
    if(const char* env=std::getenv("TELA_MAGI2_EXPERT_GROUP"))options.expert_group_size=integer(env,"expert group");
    if(const char* env=std::getenv("TELA_MAGI2_ROW_CHUNK"))options.row_chunk=integer(env,"row chunk");
    if(const char* env=std::getenv("TELA_MAGI2_EXPERT_CHUNK"))options.expert_chunk=integer(env,"expert chunk");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA"))options.liteca=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_HYBRID"))options.liteca_hybrid=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_STEP_CLOCK"))options.liteca_step_clock=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_TAIL"))options.liteca_tail=integer(env,"LiteCa tail");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_AUDIO_MIX"))options.liteca_audio_mix=real(env,"LiteCa audio mix");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_WARMUP"))options.liteca_warmup=integer(env,"LiteCa warmup");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_REFRESH"))options.liteca_refresh=integer(env,"LiteCa refresh");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_RANK"))options.liteca_rank=integer(env,"LiteCa rank");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_MAX_SKIP"))options.liteca_max_skip=integer(env,"LiteCa max skip");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_VIDEO_ERROR"))options.liteca_video_error=real(env,"LiteCa video error");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_AUDIO_ERROR"))options.liteca_audio_error=real(env,"LiteCa audio error");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_REQUIRE_SKIP"))options.liteca_require_skip=std::string(env)=="1";
    if(options.liteca_require_skip&&(!options.liteca||options.liteca_max_skip<=0))
      throw std::invalid_argument("require-skip needs enabled LiteCa and a positive skip limit");
    if(options.liteca_hybrid&&!options.liteca)throw std::invalid_argument("hybrid mode requires LiteCa");
    if(const char* env=std::getenv("TELA_MAGI2_DENSE_CACHE_MIB")){
      const int mib=integer(env,"dense MLP cache MiB");
      if(mib<0||mib>4096)throw std::invalid_argument("dense MLP cache must be 0..4096 MiB");
      options.dense_cache_bytes=std::uint64_t(mib)<<20;
    }
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_PHASE_IO"))options.liteca_phase_io=std::string(env)=="1";
    if(options.liteca_step_clock&&!options.liteca)throw std::invalid_argument("LiteCa step clock requires LiteCa");
    if(options.liteca_phase_io&&(!options.liteca||options.liteca_hybrid||options.liteca_rank!=1))
      throw std::invalid_argument("LiteCa phase IO requires full rank-1 LiteCa");
    if(const char* env=std::getenv("TELA_MAGI2_LITECA_CACHE_GIB")){
      const int gib=integer(env,"LiteCa cache GiB");
      if(gib<1||gib>96)throw std::runtime_error("LiteCa cache must be 1..96 GiB");
      options.liteca_cache_bytes=std::uint64_t(gib)<<30;
    }
    if(const char* env=std::getenv("TELA_MAGI2_FP4_ATTN"))options.fp4_attention=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_ADAPTIVE_ATTN"))options.adaptive_attention=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_ADAPTIVE_TAU"))options.adaptive_tau=real(env,"adaptive tau");
    if(const char* env=std::getenv("TELA_MAGI2_ADAPTIVE_LOCAL_TILES"))options.adaptive_local_tiles=integer(env,"adaptive local tiles");
    if(const char* env=std::getenv("TELA_MAGI2_ADAPTIVE_WARMUP"))options.adaptive_warmup_steps=integer(env,"adaptive warmup");
    if(const char* env=std::getenv("TELA_MAGI2_ADAPTIVE_TAIL"))options.adaptive_tail_steps=integer(env,"adaptive tail");
    if(const char* env=std::getenv("TELA_MAGI2_ADAPTIVE_MIN_ROWS"))options.adaptive_min_rows=integer(env,"adaptive min rows");
    if(const char* env=std::getenv("TELA_MAGI2_SPECTRAL_SCALE"))options.spectral_scale=real(env,"spectral scale");
    if(const char* env=std::getenv("TELA_MAGI2_SPECTRAL_SWITCH"))options.spectral_switch_step=integer(env,"spectral switch step");
    if(const char* env=std::getenv("TELA_MAGI2_GRID_T"))options.grid_t=integer(env,"grid T");
    if(const char* env=std::getenv("TELA_MAGI2_GRID_H"))options.grid_h=integer(env,"grid H");
    if(const char* env=std::getenv("TELA_MAGI2_GRID_W"))options.grid_w=integer(env,"grid W");
    if(const char* env=std::getenv("TELA_MAGI2_FUSED_EXPERT_IO"))options.fused_expert_io=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_ROOFLINE"))options.roofline_streaming=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_PCIE_GBPS"))options.assumed_pcie_gbps=real(env,"assumed PCIe GB/s");
    if(const char* env=std::getenv("TELA_MAGI2_FP4_TFLOPS"))options.assumed_fp4_tflops=real(env,"assumed FP4 TFLOPS");
    if(const char* env=std::getenv("TELA_MAGI2_LAYER_CACHE"))options.layer_cache=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_GROUP_QUANT"))options.group_quant=std::string(env)=="1";
    if(const char* env=std::getenv("TELA_MAGI2_LOOKAHEAD_HEADS"))options.lookahead_heads=integer(env,"lookahead heads");
    if(options.group_quant&&(!options.fused_expert_io||options.expert_group_size<2||options.expert_chunk%4))
      throw std::invalid_argument("group quantization requires grouped fused experts and a multiple-of-four chunk");
    const char* cache_env=std::getenv("TELA_MAGI2_CACHE_GIB");
    if(cache_env){
      const int gib=integer(cache_env,"cache GiB");
      if(gib<0||gib>96)throw std::runtime_error("cache GiB must be 0..96");
      options.expert_cache_bytes=std::uint64_t(gib)<<30;
      if(gib&&!options.native_experts_fp4)throw std::runtime_error("resident expert cache requires native FP4 opt-in");
    }
    if(const char* reserve=std::getenv("TELA_MAGI2_CACHE_RESERVE_GIB")){
      const int gib=integer(reserve,"cache reserve GiB");
      if(gib<4||gib>96)throw std::runtime_error("cache reserve must be 4..96 GiB");
      options.cache_reserve_bytes=std::uint64_t(gib)<<30;
    }
    if(options.native_experts_fp4)std::cerr<<"magi2 experimental native NVFP4 routed-expert compute enabled\n";
    std::unique_ptr<ResidentBatch> batch;
    if(jobs.size()>1)batch=std::make_unique<ResidentBatch>(arch,weights,s,options);
    for(const auto& job:jobs){
      const auto before=std::chrono::steady_clock::now();
      Safetensors input(job.src);
      const auto& mode=input.at("modality");
      if(mode.dtype!=Dtype::u8||mode.shape.size()!=1||mode.shape[0]<=0||
         mode.shape[0]>std::numeric_limits<int>::max()||std::uint64_t(mode.shape[0])!=mode.bytes)
        throw std::runtime_error("modality must be a nonempty U8 vector");
      const int rows=int(mode.shape[0]),valid=job.valid?integer(job.valid,"valid rows"):rows;
      if(valid<1||valid>rows)throw std::runtime_error("invalid valid rows");
      std::vector<std::uint8_t> mods(mode.bytes);
      std::memcpy(mods.data(),mode.data,mode.bytes);
      const auto layout=sort_modalities(mods);
      const int textrows=int(layout.sizes[2]), av_width=std::max(arch.video_channels,arch.audio_channels), coord_width=arch.multimodal_rope?10:9;
      DevFloat latent(mul(rows,av_width)),text(mul(textrows,arch.text_channels)),
        coords(mul(rows,coord_width)),time(sample?0:mul(rows,arch.time_channel_dim)),result(mul(rows,av_width));
      latent.from(expect_tensor(input,"x",Dtype::f32,{rows,av_width}),s);
      if(textrows)text.from(expect_tensor(input,"text",Dtype::f32,{textrows,arch.text_channels}),s);
      coords.from(expect_tensor(input,"coords",Dtype::f32,{rows,coord_width}),s);
      if(!sample)time.from(expect_tensor(input,"time_features",Dtype::f32,{rows,arch.time_channel_dim}),s);
      // A private per-job directory can carry precise completed Euler states.
      // The caller must ensure that config, weights and prepared sequence are
      // identical to the original job (bridge.py verifies job identity).
      std::filesystem::path step_dir;
      std::vector<float> step_host;
      if(const char* path=std::getenv("TELA_MAGI2_STEP_DIR");path&&*path){
        if(!sample)throw std::runtime_error("step directory only supported in sample mode");
        step_dir=path;std::filesystem::create_directories(step_dir);
        auto step_path=[&](int step){return step_dir/("step-"+std::to_string(step)+".safetensors");};
        for(int i=arch.inference_steps;i>0;--i)if(std::filesystem::exists(step_path(i))){
          Safetensors state(step_path(i));
          const auto& step=expect_tensor(state,"completed_steps",Dtype::i32,{});
          std::int32_t recorded{};std::memcpy(&recorded,step.data,sizeof(recorded));
          if(recorded!=i)throw std::runtime_error("step checkpoint number mismatch");
          latent.from(expect_tensor(state,"latents",Dtype::f32,{rows,av_width}),s);
          CUDA_CHECK(cudaStreamSynchronize(s));
          options.start_step=i;
          std::cerr<<"magi2 resuming after step "<<i<<'\n';break;
        }
        step_host.resize(result.count);
        options.on_step=[&,step_dir](int completed,const float* ptr,std::size_t n,cudaStream_t st){
          if(n!=step_host.size())throw std::runtime_error("step checkpoint shape mismatch");
          CUDA_CHECK(cudaMemcpyAsync(step_host.data(),ptr,n*sizeof(float),cudaMemcpyDeviceToHost,st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          const std::int32_t step=completed;
          std::vector<std::pair<std::string,TensorView>> values{
            {"latents",{Dtype::f32,{rows,av_width},reinterpret_cast<const std::byte*>(step_host.data()),n*sizeof(float),0}},
            {"completed_steps",{Dtype::i32,{},reinterpret_cast<const std::byte*>(&step),sizeof(step),0}}};
          const auto final=step_dir/("step-"+std::to_string(completed)+".safetensors");
          if(std::filesystem::exists(final))throw std::runtime_error("refusing to overwrite completed checkpoint");
          const auto tmp=step_dir/("partial-"+std::to_string(completed)+"-"+
                   std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".safetensors");
          write_safetensors(tmp,values);
          std::filesystem::rename(tmp,final);
        };
      }
      const ForwardInput req{rows,valid,latent.p,text.p,coords.p,time.p,mods};
      if(sample){
        const SampleCounts counts{integer(argv[6],"video rows"),integer(argv[7],"audio rows"),integer(argv[8],"locked video rows")};
        if(batch)batch->sample(req,counts,result.p);
        else sample_streamed(arch,weights,req,counts,result.p,s,options);
      }else if(batch)batch->forward(req,result.p);
      else forward_streamed(arch,weights,req,result.p,s,options);
      std::vector<float> host(result.count);
      CUDA_CHECK(cudaMemcpyAsync(host.data(),result.p,result.count*sizeof(float),cudaMemcpyDeviceToHost,s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      TensorView view{Dtype::f32,{rows,av_width},reinterpret_cast<const std::byte*>(host.data()),host.size()*sizeof(float),0};
      std::vector<std::pair<std::string,TensorView>> tensors{{sample?"latents":"velocity",std::move(view)}};
      std::vector<std::pair<std::string,std::string>> meta{{"family","magi2"},{"stage",sample?"prepared_sequence_sampler":"single_transformer_forward"},{"compute",options.native_experts_fp4?"nvfp4_experts_experimental":"bf16_experimental"},{"liteca_requested",options.liteca?(options.liteca_hybrid?"audio_mhc_video_hold_experimental":"mhc_online_experimental"):"off"},{"expert_group_size",std::to_string(options.expert_group_size)},{"roofline_requested",options.roofline_streaming?"group_planner":"off"},{"spectral_scale",std::to_string(options.spectral_scale)},{"fp4_attention_requested",options.fp4_attention?"native_nvfp4_gqa":"off"},{"adaptive_attention_requested",options.adaptive_attention?"sol_style_experimental":"off"},{"video_window_rows",std::to_string(options.video_window_rows)},{"dense_compute",options.native_dense_fp4?"nvfp4_when_packed":"bf16"},{"prefetch",options.prefetch_experts?"expert_double_buffer":"off"},{"cache_policy",options.layer_cache?"whole_layers":"frequency"},{"packed_cache_bytes",std::to_string(options.expert_cache_bytes)}};
      if(options.liteca_step_clock)meta.emplace_back("liteca_clock","step");
      if(options.liteca_phase_io)meta.emplace_back("liteca_phase_io","1");
      if(options.liteca_audio_mix!=1.f)meta.emplace_back("liteca_audio_mix",std::to_string(options.liteca_audio_mix));
      if(options.dense_cache_bytes)meta.emplace_back("dense_cache_limit_bytes",std::to_string(options.dense_cache_bytes));
      if(options.group_quant)meta.emplace_back("group_quant","packed_rows");
      if(options.lookahead_heads)meta.emplace_back("lookahead_heads",std::to_string(options.lookahead_heads));
      write_safetensors(job.dst,tensors,meta);
      std::cout<<(sample?"wrote sampled MAGI-2 latents: ":"wrote one MAGI-2 denoiser forward: ")<<job.dst<<'\n';
      if(batch)std::cerr<<"magi2 batch item seconds "
                         <<std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count()<<'\n';
    }
    return 0;
  }catch(const std::exception& e){std::cerr<<"magi2 forward: "<<e.what()<<'\n';return 1;}
}
