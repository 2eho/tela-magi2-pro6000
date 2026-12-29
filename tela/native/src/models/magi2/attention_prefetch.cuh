// Route counts depend on attention. Only speculate on weights, never on
// routes. A complete head prefix makes the staged index equal to the bank ID.
class AttentionPrefetch {
 public:
  AttentionPrefetch(const ArchConfig& arch, const ForwardOptions& opts, NativeCache& cache)
      : arch_(arch), cache_(cache), batch_(opts.expert_group_size), ready_(gpu::Event::create()) {
    const int d = arch.expert_input_width(), f = arch.expert_width;
    const int count = lookahead_banks(opts.lookahead_heads, arch.expert_heads, arch.experts_per_head,
                                      opts.layer_cache && opts.prefetch_experts && opts.group_quant);
    const auto stride = cache.bank_bytes(d, f);
    const auto gu = linear::nvfp4::weight_bytes(2 * f, d, false);
    storage_ = Device<std::uint8_t>(product(count, stride));
    slots_.reserve(count);
    for (int j = 0; j < count; ++j) {
      auto* ptr = storage_.get() + stride * j;
      slots_.emplace_back(d, f, ptr, ptr + gu);
    }
    cache.ensure_uploader();
    if (!cache.batch_io || cache.batch_io->max_jobs < 2 * batch_)
      cache.batch_io = std::make_unique<BatchIo>(batch_, d, f);
    fresh_.reserve(batch_);
  }

  std::span<ExpertSlot> stage(const Safetensors& ws, const std::string& prefix, S compute) {
    const int d = arch_.expert_input_width(), f = arch_.expert_width, banks = arch_.expert_count();
    const ExpertBank gu(ws, prefix + "W_gate_up", banks, 2 * f, d);
    const ExpertBank dw(ws, prefix + "W_down", banks, d, f);
    const auto copy = cache_.copy_stream.get();
    // The preceding layer drained both streams before returning. Enqueue
    // the same repack operations as a routed load on the same copy stream.
    for (std::size_t j = 0; j < slots_.size();) {
      fresh_.clear();
      while (j < slots_.size() && fresh_.size() < std::size_t(batch_)) {
        fresh_.emplace_back(j, &slots_[j]);
        ++j;
      }
      cache_.dma_bytes += cache_.batch_io->load(gu, dw, fresh_, copy, cache_.uploader.get(), cache_.staging);
      ++cache_.dma_batches;
    }
    ready_.record(copy);
    ready_.wait_on(compute);
    return slots_;
  }

  ~AttentionPrefetch() {
    // Also cover exceptions between attention submission and routed_experts.
    cache_.uploader->drain();
    gpu::drain_teardown(cache_.copy_stream.get());
    cache_.staging.reset();
  }

 private:
  const ArchConfig& arch_;
  NativeCache& cache_;
  int batch_;
  gpu::Event ready_;
  Device<std::uint8_t> storage_;
  std::vector<ExpertSlot> slots_;
  std::vector<std::pair<std::size_t, ExpertSlot*>> fresh_;
};
