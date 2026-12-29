// Prefer a cold bank to duplicating a memory-backed one.
struct LayerLocation {
  int layer;
  std::uint64_t cold_bytes{};
  std::vector<os::PrefaultRange> cold_ranges;
};

std::vector<LayerLocation> rank_layers(const ArchConfig& a, const Safetensors& ws) {
  std::vector<LayerLocation> layers;
  layers.reserve(a.moe_layers.size());
  for (const int layer : a.moe_layers) {
    const auto prefix = "block.layers." + std::to_string(layer) + ".mlp.moe_mlp.";
    const auto d = a.expert_input_width(), f = a.expert_width, banks = a.expert_count();
    const ExpertBank gu(ws, prefix + "W_gate_up", banks, 2 * f, d);
    const ExpertBank dw(ws, prefix + "W_down", banks, d, f);
    if (!gu.quantized() || !dw.quantized())
      throw std::invalid_argument("magi2 resident cache requires packed expert weights");
    LayerLocation loc{layer, 0, {}};
    for (const TensorView* t : {gu.packed, gu.scales, dw.packed, dw.scales}) {
      const auto src = ws.slice(*t);
      if (!src.file) continue;
      constexpr std::size_t stripe = 64u << 20;
      for (std::size_t pos = 0; pos < t->bytes;) {
        const auto n = std::min(stripe, t->bytes - pos);
        if (!src.file->is_cached(src.offset_bytes + pos, n)) {
          loc.cold_ranges.push_back({t->data + pos, n});
          loc.cold_bytes += n;
        }
        pos += n;
      }
    }
    layers.push_back(std::move(loc));
  }
  std::stable_sort(layers.begin(), layers.end(),
                   [](const auto& x, const auto& y) { return x.cold_bytes > y.cold_bytes; });
  return layers;
}

// Whole-bank placement, disjoint from the host cache.
void stage_resident_layers(const ArchConfig& a, const Safetensors& ws,
                           const ForwardOptions& opts, NativeCache& cache, int rows) {
  const int early = lookahead_banks(opts.lookahead_heads, a.expert_heads, a.experts_per_head,
                                    opts.layer_cache && opts.prefetch_experts && opts.group_quant);
  if (!opts.layer_cache) return;
  if (!opts.native_experts_fp4 || !linear::device_has_fp4() || opts.expert_group_size < 2 ||
      opts.expert_group_size > 32 || opts.roofline_streaming || !cache.capacity)
    throw std::invalid_argument("magi2 whole-layer cache requires grouped native NVFP4, fixed grouping and a budget");

  const int d = a.expert_input_width(), f = a.expert_width, banks = a.expert_count();
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  if (opts.group_quant) {
    if (!opts.fused_expert_io || opts.expert_chunk % 4 || d % 64 || f % 64 || rows <= 0)
      throw std::invalid_argument("magi2 invalid grouped output geometry");
    const auto pairs = product(size(rows, a.top_k), d);  // Account separately from layer scratch.
    if (pairs > cache.grouped_output.n) {
      cache.grouped_output = Device<B>();
      cache.grouped_output = Device<B>(pairs);
      std::fprintf(stderr, "magi2 grouped output workspace %.3f MiB\n", double(pairs * sizeof(B)) / (1u << 20));
    }
  }
  if (cache.resident_storage.get()) {
    if (opts.group_quant) require_free_vram(device, cache.reserve >> 20);
    return;
  }
  const auto gu_bytes = linear::nvfp4::weight_bytes(2 * f, d, false);
  const auto bank_bytes = cache.bank_bytes(d, f);
  const auto layer_bytes = product(bank_bytes, banks);
  if (!layer_bytes || (bank_bytes % 16) || (gu_bytes % 16))
    throw std::invalid_argument("magi2 invalid packed expert layout");
  const auto count = std::min<std::size_t>(a.moe_layers.size(), cache.capacity / layer_bytes);
  if (!count) throw std::invalid_argument("magi2 --cache-gib too small for a whole MoE layer");
  const auto total = product(layer_bytes, count);
  const auto extra = count < a.moe_layers.size() ? product(bank_bytes, early) : 0;
  if (extra > std::numeric_limits<std::uint64_t>::max() - total ||
      cache.reserve > std::numeric_limits<std::uint64_t>::max() - total - extra)
    throw std::overflow_error("magi2 resident size overflow");
  require_free_vram(device, ((total + extra + cache.reserve - 1) >> 20) + 1);
  cache.resident_storage = Device<std::uint8_t>(total);
  const auto layers = rank_layers(a, ws);
  if (opts.prefetch_experts) {
    std::vector<os::PrefaultRange> warm;
    for (std::size_t i = count; i < layers.size(); ++i) {
      const auto& ranges = layers[i].cold_ranges;
      warm.insert(warm.end(), ranges.begin(), ranges.end());
    }
    if (!warm.empty()) cache.host_reader.start(std::move(warm));
  }
  cache.ensure_uploader();
  const auto s = cache.copy_stream.get();
  const int batch = opts.expert_group_size;
  BatchIo io(batch, d, f);
  std::vector<std::pair<std::size_t, ExpertSlot*>> fresh;
  fresh.reserve(batch);
  auto guard = tela::ScopeGuard([&] {
    cache.uploader->drain();
    gpu::drain_teardown(s);
  });
  for (std::size_t i = 0; i < count; ++i) {
    const int layer = layers[i].layer;
    const auto prefix = "block.layers." + std::to_string(layer) + ".mlp.moe_mlp.";
    const ExpertBank gu(ws, prefix + "W_gate_up", banks, 2 * f, d);
    const ExpertBank dw(ws, prefix + "W_down", banks, d, f);
    auto& slots = cache.resident_layers[layer];
    slots.reserve(banks);
    auto* storage = cache.resident_storage.get() + layer_bytes * i;
    for (int j = 0; j < banks; ++j) {
      auto* base = storage + bank_bytes * j;
      slots.emplace_back(d, f, base, base + gu_bytes);
      fresh.emplace_back(j, &slots.back());
      if (fresh.size() == std::size_t(batch) || j + 1 == banks) {
        cache.dma_bytes += io.load(gu, dw, fresh, s, cache.uploader.get(), cache.staging);
        ++cache.dma_batches;
        fresh.clear();
      }
    }
    cache.uploader->drain();
    gpu::sync_setup(s);
    cache.staging.reset();
    // Only discard packed bank pages. Dense weights are still needed.
    for (const TensorView* t : {gu.packed, gu.scales, dw.packed, dw.scales})
      ws.advise_dontneed(t->data, t->bytes);
    os::trim_working_set(layer_bytes);
    std::fprintf(stderr, "magi2 resident layer %d ready (%zu/%zu)\n", layer, i+1, count);
  }
  cache.used = total;
  cache.quota = 0;
  std::fprintf(stderr, "magi2 resident cache %.3f GiB, %zu layers, %d banks/layer\n",
               double(total) / (1ull << 30), count, banks);
}
