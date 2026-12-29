// Included by forward.cu after the CUDA/device and model helpers.
// MAGI-2 adaptation of Tela's LiteCa: online low-rank gate-trajectory basis,
// exact full-anchor residuals, aggregate mHC correction banks, bounded
// residual extrapolation and output-space TTC. Not the H3 AdaLN adapter.
__global__ void liteca_damp_audio(float* prediction,const float* last,std::size_t n,float mix){
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(blockDim.x)*gridDim.x)
    prediction[i]=fmaf(mix,prediction[i]-last[i],last[i]);
}
struct MagiLiteCa {
  struct Anchor {
    int step=-1;
    std::array<double,liteca::k_max_rank> alpha{};
    Device<B> residual,banks;
  };
  using Alpha=std::array<double,liteca::k_max_rank>;
  const ArchConfig& arch;
  const ForwardOptions& opts;
  SampleCounts counts;
  int rows{},wide{},active_rows{},rank{},feature_dim{},next{},recorded{},consecutive{};
  int anchors_run{},skips_run{};
  liteca::Schedule schedule{};
  bool enabled{},ready{},guard_ok{},forecast_ready{};
  double forecast_ratio{};
  int video_begin{},audio_begin{},video_count{},audio_count{};
  std::size_t elems{};
  std::vector<float> gate_samples,gate_stats;
  std::vector<double> mean;
  liteca::Basis basis;
  Alpha coeff{};
  Device<float> stats,weights,accum,predicted,last_velocity;
  Device<B> compact_in,compact_out;
  std::array<Anchor,2> history;
  // After forecasting, fitting needs only sampled rows from the expired bank.
  static constexpr int fit_rows=32;
  struct SampleRows { Device<B> residual,banks; };
  std::array<SampleRows,2> expired;
  Device<B> sample_rows(const B* base,const std::vector<std::int32_t>& idx,S s)const{
    Device<B> saved(product(idx.size(),wide));
    for(std::size_t i=0;i<idx.size();++i)
      CUDA_CHECK(cudaMemcpyAsync(saved.get()+i*wide,base+size(idx[i],wide),
        wide*sizeof(B),cudaMemcpyDeviceToDevice,s));
    return saved;
  }
  void start_full(S s){
    if(recorded==2){
      auto& old=history[next];
      for(int m=0;m<2;++m){
        const int n=m?audio_count:video_count;
        if(!n)continue;
        const auto idx=liteca::sample_even_rows(0,n,fit_rows);
        const auto off=m?size(video_count,wide):0;
        expired[m].residual=sample_rows(old.residual.get()+off,idx,s);
        expired[m].banks=sample_rows(old.banks.get()+off,idx,s);
      }
      old.residual=Device<B>();
      old.banks=Device<B>();
    }
    accum=Device<float>(elems);
  }

  std::uint64_t cache_bytes(int k)const{
    // Per rank and element, each of two BF16 bank slots takes 2 bytes. The FP32 accumulator takes 4.
    const auto latent=size(rows,std::max(arch.video_channels,arch.audio_channels));
    return std::uint64_t(elems)*(std::uint64_t(k)*8+8)
          +std::uint64_t(latent)*8+std::uint64_t(feature_dim)*(k+1)*4;
  }
  bool fits(std::uint64_t need,std::size_t free)const{
    // The phased rank-1 layout holds one BF16 residual/bank pair during the layer loop
    // and an FP32 accumulator. Forecast has two pairs and compact I/O.
    // At commit I/O becomes the next pair. Bound the larger transient
    // alongside two pairs, plus the sampled fitting rows.
    const auto io=opts.liteca_phase_io?std::uint64_t(elems)*4:0;
    const auto scratch=opts.liteca_phase_io?std::uint64_t(wide)*fit_rows*16:0;
    const auto projection=std::uint64_t(wide+arch.text_channels)*opts.row_chunk*sizeof(float);
    const auto state=std::uint64_t(rows)*wide*sizeof(B);
    const auto transient=io?io+projection+state+(std::uint64_t(64)<<20):0;
    const auto room=std::max<std::uint64_t>(opts.cache_reserve_bytes,transient);
    return need<=opts.liteca_cache_bytes&&free>room&&need-2*io+scratch<=free-room;
  }
  MagiLiteCa(const ArchConfig& a,int n,SampleCounts c,const ForwardOptions& o)
      :arch(a),opts(o),counts(c),rows(n),wide(a.hidden*4),
       active_rows(c.video_rows-c.locked_video_rows+c.audio_rows),
       feature_dim(a.layers*2*2*20),enabled(o.liteca) {
    video_begin=c.locked_video_rows;video_count=c.video_rows-c.locked_video_rows;audio_count=c.audio_rows;
    if(!enabled)return;
    if(o.liteca_phase_io&&o.liteca_rank!=1)
      throw std::invalid_argument("MAGI-2 phased LiteCa requires rank 1");
    if(o.liteca_hybrid){
      video_count=0;active_rows=audio_count;
    }
    if(o.liteca_tail<1||o.liteca_tail>a.inference_steps||
       !std::isfinite(o.liteca_audio_mix)||o.liteca_audio_mix<=0||o.liteca_audio_mix>1||
       (!o.liteca_hybrid&&!o.liteca_phase_io&&o.liteca_audio_mix!=1.f))
      throw std::runtime_error("magi2 LiteCa: invalid tail or audio mix");
    if(o.liteca_rank<1||o.liteca_rank>3||o.liteca_warmup<3||o.liteca_warmup>8||
       o.liteca_refresh<2||o.liteca_refresh>5||o.liteca_max_skip<0||o.liteca_max_skip>2||
       !std::isfinite(o.liteca_video_error)||!std::isfinite(o.liteca_audio_error)||
       o.liteca_video_error<=0||o.liteca_audio_error<=0||o.liteca_video_error>1||o.liteca_audio_error>1)
      throw std::runtime_error("magi2 LiteCa: invalid rank/warmup/refresh/skip/error setting");
    if(a.inference_steps<liteca::k_min_steps||
       a.inference_steps-o.start_step<o.liteca_warmup+4+o.liteca_tail||!active_rows||!o.liteca_max_skip){
      enabled=false;std::fprintf(stderr,"magi2 LiteCa: insufficient remaining steps, using full forwards\n");return;
    }
    schedule=liteca::default_schedule(a.inference_steps);
    schedule.warmup=o.start_step+o.liteca_warmup+2;
    schedule.refresh=o.liteca_refresh;schedule.k_rank=o.liteca_rank;
    elems=size(active_rows,wide);
    const auto free=::tela::cuda::device_vram_info().free_bytes;
    if(!fits(cache_bytes(1),free)){
      std::fprintf(stderr,"magi2 LiteCa preflight: rank 1 needs %.3f GiB, free %.3f GiB, reserve %.3f GiB\n",
                   double(cache_bytes(1))/(1ull<<30),double(free)/(1ull<<30),double(opts.cache_reserve_bytes)/(1ull<<30));
      disable("minimum rank does not fit");return;
    }
    stats=Device<float>(feature_dim);gate_stats.resize(feature_dim);
    coeff.fill(1.0);
  }
  void release_history(){
    enabled=false;ready=false;guard_ok=false;forecast_ready=false;
    compact_in=Device<B>();compact_out=Device<B>();stats=Device<float>();weights=Device<float>();accum=Device<float>();
    predicted=Device<float>();last_velocity=Device<float>();
    for(auto& h:history){h.residual=Device<B>();h.banks=Device<B>();h.step=-1;}
    for(auto& e:expired){e.residual=Device<B>();e.banks=Device<B>();}
  }
  void disable(const char* why){
    release_history();
    std::fprintf(stderr,"magi2 LiteCa disabled: %s; continuing full forwards\n",why);
  }
  LiteCaRecord record(int module)const{
    if(!enabled)return {};
    LiteCaRecord r{};r.video_begin=video_begin;r.video_count=video_count;
    r.audio_begin=audio_begin;r.audio_count=audio_count;
    r.stats=stats.get()+std::size_t(module)*40;
    if(ready){r.rank=rank;r.banks=accum.get();r.basis=weights.get()+std::size_t(module)*rank*40;}
    return r;
  }
  void gather(const B* src,B* dst,S s)const{
    if(video_count)CUDA_CHECK(cudaMemcpyAsync(dst,src+size(video_begin,wide),
        size(video_count,wide)*sizeof(B),cudaMemcpyDeviceToDevice,s));
    if(audio_count)CUDA_CHECK(cudaMemcpyAsync(dst+size(video_count,wide),src+size(audio_begin,wide),
        size(audio_count,wide)*sizeof(B),cudaMemcpyDeviceToDevice,s));
  }
  std::array<const Anchor*,2> ordered()const{
    if(recorded<2)return {nullptr,nullptr};
    return {&history[next],&history[1-next]};
  }
  Alpha observe_alpha()const{
    Alpha out{};
    for(int k=0;k<rank;++k){
      const auto* w=basis.weights.data()+std::size_t(k)*feature_dim;
      for(int i=0;i<feature_dim;++i)out[k]+=(double(gate_stats[i])-mean[i])*double(w[i]);
    }
    return out;
  }
  void prepare_basis(S s){
    if(enabled&&!ready&&gate_samples.size()>=size(opts.liteca_warmup,feature_dim))init_basis(s);
  }
  bool rebuild_io()const{return ready&&enabled&&opts.liteca_phase_io;}
  void allocate_io(){
    compact_in=Device<B>(elems);
    compact_out=Device<B>(elems);
  }
  void release_io(){
    compact_in=Device<B>();
    compact_out=Device<B>();
  }
  void capture_output(const B* states,S s){
    allocate_io();
    gather(states,compact_out.get(),s);
  }
  void init_basis(S s){
    mean.assign(feature_dim,0.0);
    const int n=int(gate_samples.size()/feature_dim);
    for(int j=0;j<n;++j)for(int i=0;i<feature_dim;++i)mean[i]+=double(gate_samples[size(j,feature_dim)+i])/n;
    basis=liteca::build_basis(gate_samples,n,feature_dim,opts.liteca_rank,arch.layers*2);
    rank=basis.live_rank;
    if(rank<=0){disable("no live gate-trajectory components");return;}
    const auto latent=size(rows,std::max(arch.video_channels,arch.audio_channels));
    const auto need=cache_bytes(rank);
    const auto free=::tela::cuda::device_vram_info().free_bytes;
    std::fprintf(stderr,"magi2 LiteCa admission: need %.3f GiB, free %.3f GiB, reserve %.3f GiB, hybrid=%d\n",
                 double(need)/(1ull<<30),double(free)/(1ull<<30),double(opts.cache_reserve_bytes)/(1ull<<30),int(opts.liteca_hybrid));
    if(!fits(need,free)){
      disable("compact cache exceeds configured capacity/free-VRAM reserve");return;
    }
    try{
      if(!opts.liteca_phase_io){
        allocate_io();
        accum=Device<float>(product(elems,rank));
        for(auto& h:history){h.residual=Device<B>(elems);h.banks=Device<B>(product(elems,rank));}
      }
      weights=Device<float>(size(feature_dim,rank));
      predicted=Device<float>(latent);last_velocity=Device<float>(latent);
    }catch(const std::exception&){disable("device cache allocation failed");return;}
    // Tela's PCA weights are [rank, feature]. Reorder into one tiny block
    // [rank, modality, 20 coefficients] per mHC module.
    std::vector<float> packed(weights.n);
    for(int m=0;m<arch.layers*2;++m)for(int k=0;k<rank;++k)
      std::copy_n(basis.weights.data()+size(k,feature_dim)+m*40,40,
                  packed.data()+std::size_t(m)*rank*40+k*40);
    weights.copy(packed.data(),s);CUDA_CHECK(cudaStreamSynchronize(s));
    ready=true;gate_samples.clear();
    std::fprintf(stderr,"magi2 LiteCa gate basis ready rank=%d, active rows=%d, logical cache %.2f GiB, phased=%d\n",
                 rank,active_rows,double(need)/(1ull<<30),int(opts.liteca_phase_io));
  }
  std::array<double,2> forecast_weights(const std::array<const Anchor*,2>& h,int step,int m)const{
    const int steps[]{h[0]->step,h[1]->step};
    const auto nominal=liteca::forecast_weights(std::span<const int>(steps,2),step);
    if(opts.liteca_step_clock)return nominal;
    const double shift=m?arch.audio_shift:arch.video_shift;
    auto tau=[&](int i){const double t=1.0-double(i)/arch.inference_steps;return shift*t/(1.0+(shift-1.0)*t);};
    const double denom=tau(steps[1])-tau(steps[0]);
    if(std::fabs(denom)<1e-12)return nominal;
    const double r=(tau(step)-tau(steps[1]))/denom;
    return {-r,1.0+r};
  }
  bool forecast(int step,S s){
    const auto h=ordered();if(!h[0]||h[0]->step>=h[1]->step||step<=h[1]->step)return false;
    forecast_ratio=0.0;
    for(int m=0;m<2;++m){
      const auto n=size(m?audio_count:video_count,wide);if(!n)continue;
      const auto start=m?size(video_count,wide):0;
      const auto bank_start=m?std::size_t(rank)*size(video_count,wide):0;
      const auto w=forecast_weights(h,step,m);
      if(!std::isfinite(w[0])||!std::isfinite(w[1])||w[0]<-3.0||w[1]>4.0||w[0]>0.0)return false;
      forecast_ratio=std::max(forecast_ratio,-w[0]);
      Alpha future{};
      for(int k=0;k<rank;++k)future[k]=w[0]*h[0]->alpha[k]+w[1]*h[1]->alpha[k];
      liteca::SkipArgs args{};args.history=2;args.k_rank=rank;
      for(int i=0;i<2;++i){
        args.res[i]=h[i]->residual.get()+start;args.banks[i]=h[i]->banks.get()+bank_start;args.a[i]=float(w[i]);
        for(int k=0;k<rank;++k){
          const double val=coeff[k]*w[i]*(future[k]-h[i]->alpha[k]);
          if(!std::isfinite(val)||std::fabs(val)>1e5)return false;
          args.b[i][k]=float(val);
        }
      }
      liteca::reconstruct_skip_bf16(compact_in.get()+start,args,compact_out.get()+start,n,s);
    }
    return true;
  }
  void project(const Safetensors& ws,const B* compact,float* velocity,S s)const{
    const int owmax=std::max(arch.video_channels,arch.audio_channels);
    CUDA_CHECK(cudaMemsetAsync(velocity,0,size(rows,owmax)*sizeof(float),s));
    for(int m=0;m<2;++m){
      const int n=m?audio_count:video_count;if(!n)continue;
      const int start=m?video_count:0,orig=m?counts.video_rows:counts.locked_video_rows;
      const int out=m?arch.audio_channels:arch.video_channels;
      const int chunk=std::min(opts.row_chunk,n);
      auto w=upload<float>(ws,std::string("post_adapter.final_linear_")+(m?"audio":"video")+".weight",{out,wide},s);
      Device<float> norm(size(chunk,wide)),y(size(chunk,out));
      for(int off=0;off<n;off+=chunk){
        const int num=std::min(chunk,n-off);
        rms(compact+size(start+off,wide),norm.get(),num,wide,nullptr,s);
        gemm(norm.get(),w.get(),y.get(),num,out,wide,s);
        // Destination rows contiguous in original sequence; 48 video channels
        // are copied into the 64-column output without touching audio rows.
        CUDA_CHECK(cudaMemcpy2DAsync(velocity+size(orig+off,owmax),owmax*sizeof(float),
                   y.get(),out*sizeof(float),out*sizeof(float),num,cudaMemcpyDeviceToDevice,s));
      }
    }
  }
  // Separate video/audio quality guard. These are observed errors on full
  // anchor evaluations, not a guarantee on an unobserved skipped step.
  std::array<double,2> errors(const float* candidate,const float* target,S s)const;
  bool begin(const Safetensors& ws,const B* states,const Groups& g,float* out,int step,S s){
    if(!enabled)return false;
    if((opts.liteca_hybrid||opts.liteca_tail>1)&&step>=arch.inference_steps-opts.liteca_tail){
      // No future step can use the history. Drop it before attention and MoE.
      release_history();
      return false;
    }
    audio_begin=g.len[0];
    if(video_begin+video_count>g.len[0]||audio_count>g.len[1])throw std::runtime_error("magi2 LiteCa row layout mismatch");
    forecast_ready=false;
    if(!ready)return false;
    if(recorded>=2){
      if(opts.liteca_phase_io)allocate_io();
      gather(states,compact_in.get(),s);
      forecast_ready=forecast(step,s);
    }else if(!opts.liteca_phase_io)gather(states,compact_in.get(),s);
    if(forecast_ready){
      project(ws,compact_out.get(),predicted.get(),s);
      if(opts.liteca_hybrid){
        const int stride=std::max(arch.video_channels,arch.audio_channels);
        const auto begin=size(counts.locked_video_rows,stride);
        const auto end=size(counts.video_rows,stride);
        if(begin<end)CUDA_CHECK(cudaMemcpyAsync(predicted.get()+begin,last_velocity.get()+begin,
            (end-begin)*sizeof(float),cudaMemcpyDeviceToDevice,s));
      }
      if(audio_count>0&&opts.liteca_audio_mix<1.f){
        const int stride=std::max(arch.video_channels,arch.audio_channels);
        const auto end=size(counts.video_rows,stride),n=size(audio_count,stride);
        liteca_damp_audio<<<grids(n),k_threads,0,s>>>(predicted.get()+end,last_velocity.get()+end,n,opts.liteca_audio_mix);
        launch_check();
      }
      const bool scheduled=liteca::is_anchor_step(step,arch.inference_steps,schedule);
      if(!scheduled&&guard_ok&&forecast_ratio<=2.5&&consecutive<opts.liteca_max_skip){
        // Last real velocity bounds sudden changes; no blind multi-step reuse.
        const auto err=errors(predicted.get(),last_velocity.get(),s);
        if(err[0]<=std::max(0.4,3.0*opts.liteca_video_error)&&
           err[1]<=std::max(0.4,3.0*opts.liteca_audio_error)){
          CUDA_CHECK(cudaMemcpyAsync(out,predicted.get(),predicted.n*sizeof(float),cudaMemcpyDeviceToDevice,s));
          if(opts.liteca_phase_io)release_io();
          ++skips_run;++consecutive;
          std::fprintf(stderr,"magi2 LiteCa step %d: forecast, transformer skipped\n",step+1);
          return true;
        }
      }
    }
    if(opts.liteca_phase_io){
      release_io();
      start_full(s);
    }
    consecutive=0;accum.zero(s);
    return false;
  }
  // Timestep-wise correction: use Tela's exact RMS Jacobian and BoxRidge,
  // with MAGI-2's real FP32 head matrices and two independent modality slices.
  void fit(const Safetensors& ws,int step,const Alpha& alpha,S s){
    const auto h=ordered();if(!h[0])return;
    const int glen=rank*(rank+1)/2;
    Device<double> gram(glen),rhs(rank);gram.zero(s);rhs.zero(s);
    for(int m=0;m<2;++m){
      const int count=m?audio_count:video_count;if(!count)continue;
      const auto w=forecast_weights(h,step,m);
      if(!std::isfinite(w[0])||!std::isfinite(w[1])||w[0]<-3.0||w[1]>4.0||w[0]>0.0)return;
      const auto start=m?size(video_count,wide):0;
      const auto bank_start=m?std::size_t(rank)*size(video_count,wide):0;
      const auto modal_elems=size(count,wide);
      const int out=m?arch.audio_channels:arch.video_channels;
      const auto rows_to_fit=liteca::sample_even_rows(0,count,fit_rows);
      const int n=int(rows_to_fit.size()),ne=n*out;
      const auto idx=opts.liteca_phase_io?liteca::sample_even_rows(0,n,n):rows_to_fit;
      Device<B> out_sample,in_sample,res_sample,bank_sample;
      const B *ho=compact_out.get()+start,*hi=compact_in.get()+start;
      const B *ra=nullptr,*rb=h[1]->residual.get()+start;
      if(opts.liteca_phase_io){
        out_sample=sample_rows(ho,rows_to_fit,s);
        in_sample=sample_rows(hi,rows_to_fit,s);
        res_sample=sample_rows(rb,rows_to_fit,s);
        bank_sample=sample_rows(h[1]->banks.get()+bank_start,rows_to_fit,s);
        ho=out_sample.get();hi=in_sample.get();
        ra=expired[m].residual.get();rb=res_sample.get();
      }else ra=h[0]->residual.get()+start;
      Device<std::int32_t> d_idx(idx.size());d_idx.copy(idx.data(),s);
      Device<float> hs(size(n,wide)),delta(size(n,wide)),jvp(size(rank+1,ne));
      auto head=upload<float>(ws,std::string("post_adapter.final_linear_")+(m?"audio":"video")+".weight",{out,wide},s);
      liteca::gather_rows_bf16_to_f32(ho,d_idx.get(),hs.get(),n,wide,s);
      for(int k=0;k<=rank;++k){
        if(k<rank){
          const auto off=bank_start+std::size_t(k)*modal_elems;
          const B* srcs[]{opts.liteca_phase_io?expired[m].banks.get():h[0]->banks.get()+off,
                          opts.liteca_phase_io?bank_sample.get():h[1]->banks.get()+off};
          const float a[]{float(w[0]*(alpha[k]-h[0]->alpha[k])),float(w[1]*(alpha[k]-h[1]->alpha[k]))};
          liteca::gather_linear_bf16_to_f32(srcs,a,2,d_idx.get(),delta.get(),n,wide,s);
        }else{
          const B* srcs[]{ho,hi,ra,rb};
          const float a[]{1.f,-1.f,float(-w[0]),float(-w[1])};
          liteca::gather_linear_bf16_to_f32(srcs,a,4,d_idx.get(),delta.get(),n,wide,s);
        }
        liteca::norm_adaln_jvp_f32(liteca::HeadNorm::rms,hs.get(),delta.get(),nullptr,nullptr,1e-6f,n,wide,s);
        gemm(delta.get(),head.get(),jvp.get()+size(k,ne),n,out,wide,s);
      }
      liteca::accum_jvp_gram_f64(jvp.get(),ne,rank,gram.get(),rhs.get(),s);
      CUDA_CHECK(cudaStreamSynchronize(s));
    }
    std::vector<double> g(glen),r(rank);
    CUDA_CHECK(cudaMemcpyAsync(g.data(),gram.get(),g.size()*sizeof(double),cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaMemcpyAsync(r.data(),rhs.get(),r.size()*sizeof(double),cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if(!std::all_of(g.begin(),g.end(),[](double v){return std::isfinite(v);})||
       !std::all_of(r.begin(),r.end(),[](double v){return std::isfinite(v);}))return;
    const auto full=liteca::unpack_upper_gram(g,rank);
    liteca::BoxRidgeOptions bounds;bounds.lo=-2.0;bounds.hi=2.0;
    const auto sol=liteca::solve_box_ridge(full,r,rank,bounds);
    if(sol.converged)coeff=sol.coeffs;
  }
  void finish(const Safetensors& ws,const B* states,const float* out,int step,S s){
    if(!enabled)return;
    ++anchors_run;
    CUDA_CHECK(cudaMemcpyAsync(gate_stats.data(),stats.get(),stats.n*sizeof(float),cudaMemcpyDeviceToHost,s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if(!std::all_of(gate_stats.begin(),gate_stats.end(),[](float v){return std::isfinite(v);})){
      disable("nonfinite mHC gate observations");return;
    }
    if(!ready){
      gate_samples.insert(gate_samples.end(),gate_stats.begin(),gate_stats.end());
      if(!opts.liteca_hybrid&&!opts.liteca_phase_io&&gate_samples.size()>=size(opts.liteca_warmup,feature_dim))init_basis(s);
      return; // bank basis cannot be retroactively applied to earlier anchors
    }
    if(forecast_ready){
      const auto err=errors(predicted.get(),out,s);
      guard_ok=err[0]<=opts.liteca_video_error&&err[1]<=opts.liteca_audio_error;
      std::fprintf(stderr,"magi2 LiteCa anchor %d: video error %.4f audio error %.4f guard=%s\n",
                   step+1,err[0],err[1],guard_ok?"pass":"full");
    }else guard_ok=false;
    if(opts.liteca_phase_io)gather(states,compact_in.get(),s);
    else gather(states,compact_out.get(),s);
    const auto alpha=observe_alpha();
    fit(ws,step,alpha,s);
    auto& slot=history[next];slot.step=step;slot.alpha=alpha;
    // The independent elementwise residual kernel supports an in-place difference.
    liteca::residual_diff_bf16(compact_out.get(),compact_in.get(),
        opts.liteca_phase_io?compact_in.get():slot.residual.get(),elems,s);
    if(opts.liteca_phase_io){
      slot.residual=std::move(compact_in);
      slot.banks=std::move(compact_out);
    }
    convert(accum.get(),slot.banks.get(),accum.n,s);
    if(opts.liteca_phase_io)accum=Device<float>();
    CUDA_CHECK(cudaMemcpyAsync(last_velocity.get(),out,last_velocity.n*sizeof(float),cudaMemcpyDeviceToDevice,s));
    next=1-next;recorded=std::min(2,recorded+1);
  }
};
__global__ void liteca_error_partials(const float* x,const float* y,float2* result,
                  int video_rows,int locked,int audio_rows,int vc,int ac,int stride){
  const int m=int(blockIdx.y),offset=m?video_rows:locked,rows=m?audio_rows:video_rows-locked,width=m?ac:vc;
  const auto n=std::size_t(rows)*width;
  __shared__ float sd[256],sy[256];
  float diff=0.f,ref=0.f;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
    const auto index=(offset+i/width)*std::size_t(stride)+i%width;
    const float a=x[index],b=y[index],v=a-b;diff=fmaf(v,v,diff);ref=fmaf(b,b,ref);
  }
  const int t=int(threadIdx.x);sd[t]=diff;sy[t]=ref;__syncthreads();
  for(int k=128;k;k>>=1){if(t<k){sd[t]+=sd[t+k];sy[t]+=sy[t+k];}__syncthreads();}
  if(!t)result[m*gridDim.x+blockIdx.x]=make_float2(sd[0],sy[0]);
}
std::array<double,2> MagiLiteCa::errors(const float* candidate,const float* target,S s)const{
  constexpr int blocks=64;
  Device<float2> partial(blocks*2);
  liteca_error_partials<<<dim3(blocks,2),256,0,s>>>(candidate,target,partial.get(),counts.video_rows,
    counts.locked_video_rows,counts.audio_rows,arch.video_channels,arch.audio_channels,
    std::max(arch.video_channels,arch.audio_channels));launch_check();
  std::array<float2,blocks*2> h{};
  CUDA_CHECK(cudaMemcpyAsync(h.data(),partial.get(),sizeof(h),cudaMemcpyDeviceToHost,s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  std::array<double,2> out{};
  for(int m=0;m<2;++m){
    double diff=0,ref=0;for(int j=0;j<blocks;++j){diff+=h[m*blocks+j].x;ref+=h[m*blocks+j].y;}
    const auto n=m?size(audio_count,arch.audio_channels):size(counts.video_rows-counts.locked_video_rows,arch.video_channels);
    out[m]=n?std::sqrt(diff/(ref+1e-12*double(n))):0.0;
    if(!std::isfinite(out[m]))out[m]=std::numeric_limits<double>::infinity();
  }
  return out;
}
