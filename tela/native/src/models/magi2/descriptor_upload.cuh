// The number of rounds is data dependent. Keep source bytes alive for the
// entire layer on both streams. The small slab is reused after their drains.
class DescriptorUpload {
 public:
  void reset() noexcept {
    offset_ = 0;
    overflow_.clear();
  }

  template<class T> void copy(const Device<T>& dst, const T* src, S stream, std::size_t prefix = 0) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (!dst.n) return;
    if (!slab_)
      slab_ = try_pin(k_bytes, os::host_pin_headroom_bytes(), "magi2_descriptor_pageable");
    const auto capacity = product(dst.n, sizeof(T));
    if (prefix > capacity) throw std::invalid_argument("magi2 descriptor overflow");
    const auto bytes = prefix ? prefix : capacity;
    std::byte* item = nullptr;
    if (bytes <= k_bytes - offset_) {
      item = slab_->data() + offset_;
      offset_ += (bytes + 15) & ~std::size_t(15);
    } else {
      // Never recycle an in-flight descriptor even for unusual group sizes.
      overflow_.push_back(std::make_unique<std::byte[]>(bytes));
      item = overflow_.back().get();
    }
    std::memcpy(item, src, bytes);
    CUDA_CHECK(cudaMemcpyAsync(dst.get(), item, bytes, cudaMemcpyHostToDevice, stream));
  }

 private:
  static constexpr std::size_t k_bytes = 8u << 20;
  std::unique_ptr<Pinned> slab_;
  std::size_t offset_ = 0;
  std::vector<std::unique_ptr<std::byte[]>> overflow_;
};

struct ExpertGemm {
  std::int32_t tile_offsets[33];
  linear::nvfp4::GroupedJob jobs[32];
};
