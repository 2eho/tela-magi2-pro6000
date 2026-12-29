// Each group already has one pair of events. The banks it protects can
// share one allocation and do not need individual events.
struct PackedBanks {
  Device<std::uint8_t> storage;
  std::vector<ExpertSlot> slots;

  PackedBanks(const ArchConfig& arch, const NativeCache& cache, int count) {
    const int d = arch.expert_input_width(), f = arch.expert_width;
    const auto stride = cache.bank_bytes(d, f);
    const auto gu = linear::nvfp4::weight_bytes(2 * f, d, false);
    storage = Device<std::uint8_t>(product(count, stride));
    slots.reserve(count);
    for (int j = 0; j < count; ++j) {
      auto* ptr = storage.get() + stride * j;
      slots.emplace_back(d, f, ptr, ptr + gu);
    }
  }
};

// Route counts depend on attention. Only speculate on weights, never on
// routes. A complete head prefix makes the staged index equal to the bank ID.
class AttentionPrefetch {
 public:
  AttentionPrefetch(const ArchConfig& arch, const ForwardOptions& opts, NativeCache& cache)
      : arch_(arch), cache_(cache), batch_(opts.expert_group_size), ready_(gpu::Event::create()),
        banks_(arch, cache, lookahead_banks(opts.lookahead_heads, arch.expert_heads, arch.experts_per_head,
                                           opts.layer_cache && opts.prefetch_experts && opts.group_quant)) {
    cache.ensure_uploader();
    if (!cache.batch_io || cache.batch_io->max_jobs < 2 * batch_)
      cache.batch_io = std::make_unique<BatchIo>(batch_, arch.expert_input_width(), arch.expert_width);
    fresh_.reserve(batch_);
  }

  std::span<ExpertSlot> stage(const Safetensors& ws, const std::string& prefix, S compute) {
    const int d = arch_.expert_input_width(), f = arch_.expert_width, banks = arch_.expert_count();
    const ExpertBank gu(ws, prefix + "W_gate_up", banks, 2 * f, d);
    const ExpertBank dw(ws, prefix + "W_down", banks, d, f);
    const auto copy = cache_.copy_stream.get();
    // The preceding layer drained both streams before returning. Enqueue
    // the same repack operations as a routed load on the same copy stream.
    auto& slots = banks_.slots;
    for (std::size_t j = 0; j < slots.size();) {
      fresh_.clear();
      while (j < slots.size() && fresh_.size() < std::size_t(batch_)) {
        fresh_.emplace_back(j, &slots[j]);
        ++j;
      }
      cache_.dma_bytes += cache_.batch_io->load(gu, dw, fresh_, copy, cache_.uploader.get(), cache_.staging);
      ++cache_.dma_batches;
    }
    ready_.record(copy);
    ready_.wait_on(compute);
    return slots;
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
  PackedBanks banks_;
  std::vector<std::pair<std::size_t, ExpertSlot*>> fresh_;
};
