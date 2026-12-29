#include "models/magi2/contract.h"
#include <exception>
#include <iostream>
#include <string>
using namespace tela::models::magi2;
int main(int argc, char** argv) {
  if ((argc != 4 && argc != 6) || (std::string(argv[3]) != "bf16" && std::string(argv[3]) != "nvfp4")) {
    std::cerr << "usage: tela-magi2-inspect CONFIG.json INDEX.json bf16|nvfp4 [LAYER_HEADER.json LAYER]\n";
    return 2;
  }
  try {
    const auto a = load_arch(argv[1]);
    const auto m = inspect_index(a, argv[2], std::string(argv[3]) == "bf16" ? Format::bf16 : Format::nvfp4);
    std::cout << "MAGI-2 contract validated (index only; not inference)\n"
      << "layers=" << a.layers << " MoE=" << a.moe_layers.size()
      << " heads=" << a.expert_heads << " experts/head=" << a.experts_per_head
      << " total_experts/layer=" << a.expert_count() << " top_k=" << a.top_k
      << " expert_input_width=" << a.expert_input_width() << " expert_hidden=" << a.expert_width
      << " route_scale=" << a.route_scale << "\n"
      << "attention_q=" << a.attention_q << " attention_kv=" << a.attention_kv
      << " head_dim=" << a.attention_head_dim << " residual_streams=" << a.residual_streams
      << " steps=" << a.inference_steps << "\n"
      << "tensors=" << m.tensors << " shards=" << m.shards << " moe_banks=" << m.moe_banks
      << " routers=" << m.routers << " checkpoint_bytes=" << m.total_bytes << "\n";
    if(argc==6) {
      std::string layer_arg(argv[5]); std::size_t used{};
      const int layer=std::stoi(layer_arg,&used);
      if(used!=layer_arg.size()) throw std::runtime_error("invalid layer number");
      const auto n=inspect_expert_header(a,argv[4],layer,m.format);
      std::cout << "verified actual expert/router header: layer=" << layer << " tensors=" << n << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "MAGI-2 contract error: " << e.what() << '\n'; return 1;
  }
}
