#include "models/magi2/contract.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string_view>

namespace tela::models::magi2 {
namespace {
using json = nlohmann::json;
json read_json(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  return json::parse(in);
}
void require(bool cond, std::string_view why) {
  if (!cond) throw std::runtime_error(std::string(why));
}
void check_layers(const std::vector<int>& ids, int layers) {
  std::set<int> unique;
  for (auto id : ids)
    require(id >= 0 && id < layers && unique.insert(id).second, "invalid/duplicate layer id");
}
double sigmoid(double x) {
  if (x >= 0.) return 1. / (1. + std::exp(-x));
  const double p = std::exp(x);
  return p / (1. + p);
}
} // namespace

ArchConfig load_arch(const std::filesystem::path& config) {
  const auto root = read_json(config);
  const auto& a = root.at("arch_config");
  const auto& m = a.at("moe_config");
  const auto& e = root.at("evaluation_config");
  ArchConfig c{
    a.at("num_layers"), a.at("hidden_size"), a.at("num_heads_q"), a.at("num_heads_kv"), a.at("head_dim"),
    a.at("video_in_channels"), a.at("audio_in_channels"), a.at("text_in_channels"), a.at("mhc_config").at("num_stream"),
    m.at("num_heads"), m.at("num_experts"), m.at("top_k"), m.at("expert_intermediate_size"),
    m.at("split_merge_intermediate_size").is_null() ? a.at("hidden_size").get<int>() : m.at("split_merge_intermediate_size").get<int>(),
    m.at("route_scale"), m.at("moe_layers").get<std::vector<int>>(), a.at("mm_layers").get<std::vector<int>>(),
    e.at("num_inference_steps"), e.at("shift"), e.at("audio_shift"),
    a.at("intermediate_size"), m.at("shared_expert_intermediate_size"),
    m.at("modality_specific_expert_intermediate_size"), e.at("data_proxy_config").at("time_channel_dim"),
    a.at("use_multimodal_rope")
  };
  require(c.layers > 0 && c.layers <= 1000 && c.hidden > 0 && c.attention_q > 0 && c.attention_kv > 0
      && c.attention_head_dim > 0 && c.attention_q % c.attention_kv == 0, "invalid attention configuration");
  require(c.video_channels > 0 && c.audio_channels >= c.video_channels && c.text_channels > 0 &&
      c.residual_streams > 0 && c.expert_heads > 0 && c.experts_per_head > 0 &&
      c.expert_heads <= std::numeric_limits<int>::max() / c.experts_per_head &&
      c.split_width > 0 && c.split_width % c.expert_heads == 0 &&
      c.expert_width > 0 && c.top_k > 0 && c.top_k <= c.experts_per_head &&
      std::isfinite(c.route_scale) && c.route_scale > 0, "invalid MoE configuration");
  require(c.inference_steps > 0 && std::isfinite(c.video_shift) && c.video_shift > 0 &&
      std::isfinite(c.audio_shift) && c.audio_shift > 0, "invalid denoising configuration");
  require(c.dense_width > 0 && c.shared_width > 0 && c.modality_width > 0 &&
      c.time_channel_dim > 0 && c.time_channel_dim <= c.hidden && c.hidden % c.attention_q == 0 &&
      (c.hidden / c.attention_q) % 8 == 0, "invalid MLP or RoPE configuration");
  check_layers(c.moe_layers, c.layers); check_layers(c.multimodal_layers, c.layers);
  return c;
}
IndexSummary inspect_index(const ArchConfig& a, const std::filesystem::path& index, Format format) {
  const auto root = read_json(index);
  const auto& w = root.at("weight_map");
  require(w.is_object() && !w.empty(), "weight_map must be nonempty object");
  const auto bytes = root.at("metadata").at("total_size");
  require(bytes.is_number_unsigned() || (bytes.is_number_integer() && bytes.get<std::int64_t>() > 0), "invalid total_size");
  const auto total = bytes.get<std::uint64_t>();
  require(total > 0, "empty weights");
  std::set<std::string> shards;
  for (auto it = w.begin(); it != w.end(); ++it) {
    auto shard = it.value().get<std::string>();
    require(!shard.empty() && shard.find('/') == std::string::npos &&
      shard.find('\\') == std::string::npos && shard.find(':') == std::string::npos &&
      shard.find("..") == std::string::npos && shard.ends_with(".safetensors"), "invalid shard basename");
    shards.insert(std::move(shard));
  }
  auto has = [&](const std::string& name) {
    if (!w.contains(name)) throw std::runtime_error("missing tensor in index: " + name);
  };
  auto matrix = [&](const std::string& key) {
    has(key);
    if (format == Format::nvfp4) {
      has(key.substr(0, key.size() - 7) + ".comfy_quant");
      has(key.substr(0, key.size() - 7) + ".weight_scale");
      has(key.substr(0, key.size() - 7) + ".weight_scale_2");
    }
  };
  std::size_t banks = 0, routers = 0;
  for (int i = 0; i < a.layers; ++i) {
    auto p = "block.layers." + std::to_string(i) + ".";
    matrix(p + "attention.linear_qkv.weight");
    matrix(p + "attention.linear_proj.weight");
    bool is_moe = std::find(a.moe_layers.begin(), a.moe_layers.end(), i) != a.moe_layers.end();
    if (is_moe) {
      auto m = p + "mlp.moe_mlp.";
      has(m + "router.weight"); has(m + "router.expert_bias"); ++routers;
      for (const auto* bank : {"W_gate_up", "W_down"}) {
        auto b = m + bank;
        if (format == Format::bf16) has(b);
        else matrix(b + ".weight");
        ++banks;
      }
    } else {
      matrix(p + "mlp.gate_up_proj.weight");
      matrix(p + "mlp.down_proj.weight");
    }
  }
  return {format, total, w.size(), shards.size(), banks, routers};
}

std::size_t inspect_expert_header(const ArchConfig& a, const std::filesystem::path& header,
                                  int layer, Format format) {
  require(std::find(a.moe_layers.begin(), a.moe_layers.end(), layer) != a.moe_layers.end(), "layer is not a routed MoE layer");
  const auto j=read_json(header);
  const auto p="block.layers."+std::to_string(layer)+".mlp.moe_mlp.";
  const std::uint64_t e=a.expert_count(), d=a.expert_input_width(), f=a.expert_width;
  auto expect=[&](const std::string& name, std::string_view dtype, std::vector<std::uint64_t> shape, std::uint64_t item_bytes) {
    const auto& t=j.at(p+name);
    require(t.at("dtype").get<std::string>() == dtype, "header dtype mismatch: "+name);
    require(t.at("shape").get<std::vector<std::uint64_t>>() == shape, "header shape mismatch: "+name);
    const auto offsets=t.at("data_offsets").get<std::vector<std::uint64_t>>();
    require(offsets.size()==2 && offsets[1]>=offsets[0], "invalid data offsets: "+name);
    std::uint64_t bytes=item_bytes;
    for(auto dim : shape) { require(dim>0 && bytes<=std::numeric_limits<std::uint64_t>::max()/dim, "tensor byte overflow"); bytes*=dim; }
    require(offsets[1]-offsets[0]==bytes, "header byte size mismatch: "+name);
  };
  expect("router.weight","F32",{e,d},4);
  expect("router.expert_bias","F32",{e},4);
  std::size_t checked=2;
  for(const auto& bank: {std::pair<std::string,std::pair<std::uint64_t,std::uint64_t>>{"W_gate_up",{2*f,d}}, {"W_down",{d,f}}}) {
    const auto& name=bank.first;
    const auto rows=bank.second.first, cols=bank.second.second;
    if(format==Format::bf16) { expect(name,"BF16",{e,rows,cols},2); ++checked; }
    else {
      require(rows%128==0 && cols%64==0, "unsupported tiled NVFP4 dimensions");
      expect(name+".weight","U8",{e,rows,cols/2},1);
      expect(name+".weight_scale","F8_E4M3",{e,rows,cols/16},1);
      expect(name+".weight_scale_2","F32",{e},4);
      const auto& q=j.at(p+name+".comfy_quant");
      const auto qs=q.at("shape").get<std::vector<std::uint64_t>>();
      require(qs.size()==1 && qs[0]>0 && qs[0]<=4096, "invalid quant metadata shape");
      expect(name+".comfy_quant","U8",qs,1);
      checked+=4;
    }
  }
  return checked;
}

std::vector<Route> route_reference(std::span<const float> logits, std::span<const float> bias,
                                    int top_k, float route_scale) {
  require(logits.size() == bias.size() && top_k > 0 && std::size_t(top_k) <= logits.size() &&
      logits.size() <= std::size_t(std::numeric_limits<int>::max()) &&
      std::isfinite(route_scale) && route_scale > 0, "invalid router inputs");
  std::vector<double> scores(logits.size()), biased(logits.size());
  std::vector<int> ids(logits.size());
  std::iota(ids.begin(), ids.end(), 0);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    require(std::isfinite(logits[i]) && std::isfinite(bias[i]), "nonfinite router input");
    scores[i] = sigmoid(logits[i]); biased[i] = scores[i] + bias[i];
  }
  // Reference deterministic tie breaker; upstream torch topk tie order is not specified.
  std::partial_sort(ids.begin(), ids.begin()+top_k, ids.end(), [&](int x, int y) {
    return biased[x] == biased[y] ? x < y : biased[x] > biased[y];
  });
  double sum = 0.;
  for (int k = 0; k < top_k; ++k) sum += scores[ids[k]];
  std::vector<Route> ret;
  for (int k = 0; k < top_k; ++k) ret.push_back({ids[k], scores[ids[k]] / std::max(sum, 1e-12) * route_scale});
  return ret;
}

ExpertBatch group_routes(std::span<const Route> token_routes, std::size_t tokens,
                         int top_k, int expert_count) {
  require(top_k > 0 && expert_count >= top_k &&
          tokens <= std::numeric_limits<std::uint32_t>::max() &&
          tokens <= std::numeric_limits<std::size_t>::max() / std::size_t(top_k) &&
          token_routes.size() == tokens * std::size_t(top_k), "invalid token routes");
  ExpertBatch batch;
  batch.offsets.resize(std::size_t(expert_count)+1);
  for (const auto& r : token_routes) {
    require(r.expert >= 0 && r.expert < expert_count && std::isfinite(r.weight) && r.weight >= 0, "invalid route");
    ++batch.offsets[std::size_t(r.expert)+1];
  }
  std::partial_sum(batch.offsets.begin(), batch.offsets.end(), batch.offsets.begin());
  auto cursor = batch.offsets;
  batch.assignments.resize(token_routes.size());
  for (std::size_t i=0; i<token_routes.size(); ++i) {
    const auto& r = token_routes[i];
    batch.assignments[cursor[std::size_t(r.expert)]++] =
      {std::uint32_t(i / std::size_t(top_k)), std::uint32_t(r.expert), r.weight};
  }
  return batch;
}

PackedExpert normalize_nvfp4_expert(std::size_t rows, std::size_t cols,
                                     std::span<const std::uint8_t> codes_high_first,
                                     std::span<const std::uint8_t> scales_swizzled,
                                     float global_scale) {
  require(rows > 0 && rows % 128 == 0 && cols > 0 && cols % 64 == 0 &&
      rows <= std::numeric_limits<std::size_t>::max() / cols &&
      std::isfinite(global_scale) && global_scale > 0, "unsupported NVFP4 expert shape or global scale");
  const auto count = rows * cols;
  require(codes_high_first.size() == count / 2 && scales_swizzled.size() == count / 16,
      "NVFP4 byte count mismatch");
  PackedExpert out{rows, cols, global_scale, {}, {}};
  out.codes_low_first.resize(count / 2);
  out.scales_row_major.resize(count / 16);
  for (std::size_t i=0;i<out.codes_low_first.size();++i) {
    const auto v=codes_high_first[i];
    out.codes_low_first[i]=std::uint8_t((v >> 4) | ((v & 15u) << 4));
  }
  const auto blocks = cols / 16;
  // Source dimensions [row_tile, col_tile, row%32, row/32 within tile, col%4].
  // Logical row within a 128-row tile = 32 * (row/32) + row%32.
  for (std::size_t r=0;r<rows;++r) for (std::size_t b=0;b<blocks;++b) {
    const auto idx = ((((r/128)*(blocks/4)+b/4)*32+r%32)*4+(r%128)/32)*4+b%4;
    const auto v=scales_swizzled[idx];
    require(v <= 0x7e, "NVFP4 block scale is negative or NaN");
    out.scales_row_major[r*blocks+b]=v;
  }
  return out;
}

float nvfp4_value(const PackedExpert& e, std::size_t row, std::size_t col) {
  require(row < e.rows && col < e.cols && e.cols%16==0 && e.cols>0 &&
      e.rows<=std::numeric_limits<std::size_t>::max()/e.cols &&
      e.codes_low_first.size()==e.rows*e.cols/2 && e.scales_row_major.size()==e.rows*e.cols/16,
      "NVFP4 coordinate/size mismatch");
  const std::uint8_t byte=e.codes_low_first[row*(e.cols/2)+col/2];
  const std::uint8_t f4=std::uint8_t((byte >> ((col%2)*4)) & 15u);
  constexpr float mags[8]{0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
  const auto sf=e.scales_row_major[row*(e.cols/16)+col/16];
  require(sf<=0x7e && std::isfinite(e.global_scale) && e.global_scale>0, "invalid NVFP4 scale");
  const int exp=sf>>3, mant=sf&7;
  const float block=exp==0 ? float(mant)/512.f : std::ldexp(1.f+float(mant)/8.f,exp-7);
  const float val=mags[f4&7]*block*e.global_scale;
  return (f4&8) ? -val : val;
}

ModalityOrder sort_modalities(std::span<const std::uint8_t> modality) {
  ModalityOrder o;
  for (auto m : modality) { require(m < 3, "invalid modality"); ++o.sizes[m]; }
  o.sorted_to_original.resize(modality.size());
  o.original_to_sorted.resize(modality.size());
  std::size_t next[3]{0, o.sizes[0], o.sizes[0]+o.sizes[1]};
  for (std::size_t i=0;i<modality.size();++i) {
    const auto j = next[modality[i]]++;
    o.sorted_to_original[j] = i;
    o.original_to_sorted[i] = j;
  }
  return o;
}
} // namespace tela::models::magi2
