#include "models/magi2/contract.h"
#include "models/magi2/expert_plan.h"
#include <array>
#include <bit>
#include <fstream>
#include <iterator>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
using namespace tela::models::magi2;

namespace {
void check(bool v, const char* msg) { if(!v) throw std::runtime_error(msg); }
bool near(double a,double b,double tol=1e-7) { return std::abs(a-b) <= tol; }
template<class F> void fails(F fn) {
  bool failed=false;
  try { fn(); } catch(const std::exception&) { failed=true; }
  check(failed,"expected rejection");
}
}
static void check_expert_rounds() {
  check(lookahead_banks(0, 16, 256, false) == 0, "disabled lookahead");
  check(lookahead_banks(3, 16, 256, true) == 768, "lookahead head prefix");
  fails([]{ lookahead_banks(17, 16, 256, true); });
  fails([]{ lookahead_banks(-1, 16, 256, true); });
  fails([]{ lookahead_banks(1, 16, 256, false); });
  fails([]{ lookahead_banks(16, 16, std::numeric_limits<int>::max(), true); });
  std::array<ExpertSpan, 3> skew{{{0, 1}, {1, 8193}, {8193, 8200}}};
  std::array<ExpertRows, 4> plan{};
  check(next_expert_round(skew, plan, 1024, true) == 4096, "pack available rows");
  check(plan[0].padded == 4 && plan[1].base == 4 && plan[1].n == 4092 && plan[2].n == 0,
        "large expert borrows three spare chunks");
  check(next_expert_round(skew, plan, 1024, true) == 4096 && plan[1].begin == 4093,
        "split expert continues at correct row");
  check(next_expert_round(skew, plan, 1024, true) == 12 && plan[1].n == 4 &&
        plan[2].n == 7 && plan[2].base == 4, "partial final batch");
  check(next_expert_round(skew, plan, 1024, true) == 0, "stop at end of group");
  fails([&]{ next_expert_round(skew, plan, 5, true); });
  fails([&]{ next_expert_round(skew, plan, 0, false); });
  fails([&]{ next_expert_round(skew, std::span(plan).first(2), 1024, true); });
  skew[0] = {5, 4};
  fails([&]{ next_expert_round(skew, plan, 4, true); });

  std::mt19937 rng(22);
  for (int trial = 0; trial < 256; ++trial) {
    const int group = 1 + int(rng() % 32);
    const int chunk = 4 * (1 + int(rng() % 256));
    const int count = 1 + int(rng() % group);
    std::vector<ExpertSpan> initial;
    std::vector<ExpertRows> jobs(group);
    std::size_t total = 0;
    for (int i = 0; i < count; ++i) {
      const auto n = rng() % (chunk * 6);
      initial.push_back({total, total + n});
      total += n;
    }
    for (const bool packed : {false, true}) {
      auto spans = initial;
      std::size_t done = 0;
      for (;;) {
        const auto before = spans;
        const int used = next_expert_round(spans, jobs, chunk, packed);
        if (!used) break;
        int checked = 0;
        for (int j = 0; j < count; ++j) {
          const auto& r = jobs[j];
          check(r.begin == before[j].begin && r.begin + r.n == spans[j].begin &&
                spans[j].begin <= initial[j].end, "monotone expert source");
          check(r.n >= 0 && r.padded >= r.n && r.base + r.padded <= group * chunk,
                "expert workspace bounds");
          if (packed) {
            check(r.base == checked && !(r.padded % 4) && r.padded - r.n < 4, "scale layout");
          } else {
            check(r.base == j * chunk && r.n <= chunk && r.n == r.padded, "fixed stride");
          }
          checked += r.padded;
          done += r.n;
        }
        check(checked == used && done <= total, "expert launch length");
      }
      check(done == total, "all assignments consumed once");
    }
  }
}

int main(int argc, char** argv) {
  try {
    check_expert_rounds();
    // Bias changes the selected expert without contaminating mixture weights.
    const std::array<float,3> logits{0, 0.69314718f, -0.69314718f};
    const std::array<float,3> bias{0.f, -1.f, 1.f};
    auto r=route_reference(logits,bias,2,5.16f);
    check(r[0].expert==2 && r[1].expert==0,"biased top-k");
    check(near(r[0].weight / 5.16f, 0.4) && near(r[1].weight / 5.16f,0.6),"unbiased mixture weighting");
    check(near(r[0].weight+r[1].weight,5.16f),"normalized route scale");
    const std::array<float,3> z{0,0,0};
    auto ties=route_reference(z,z,2,1.f);
    check(ties[0].expert==0 && ties[1].expert==1,"stable tie reference");
    const std::array<float,2> extreme{-1000.f,1000.f}, zz{0.f,0.f};
    auto ex=route_reference(extreme,zz,2,1.f);
    check(ex[0].expert==1 && near(ex[0].weight,1) && near(ex[1].weight,0),"stable sigmoid");
    fails([&]{ route_reference(logits,bias,4,1.f); });
    fails([&]{ route_reference(logits,bias,1,-1.f); });

    std::mt19937 gen(42); std::uniform_real_distribution<float> dist(-8,8);
    std::vector<Route> all;
    for (int t=0;t<32;++t) {
      std::vector<float> l(256), b(256);
      for(auto& x:l) x=dist(gen);
      for(auto& x:b) x=0.1f*dist(gen);
      auto row=route_reference(l,b,8,5.16f);
      double sum=0;
      std::set<int> ids;
      for(auto x:row) { sum+=x.weight; ids.insert(x.expert); }
      check(ids.size()==8 && near(sum,5.16f),"random routing invariant");
      all.insert(all.end(),row.begin(),row.end());
    }
    auto grouped=group_routes(all,32,8,256);
    check(grouped.offsets.size()==257 && grouped.offsets.front()==0 &&
      grouped.offsets.back()==all.size(),"expert offsets");
    std::vector<double> sum_grouped(32,0.0);
    for(std::size_t e=0;e<256;++e) {
      std::uint32_t prev=0;
      for(std::size_t i=grouped.offsets[e];i<grouped.offsets[e+1];++i) {
        auto x=grouped.assignments[i];
        check(x.expert==e && x.token>=prev,"expert group is stable");
        prev=x.token;
        sum_grouped[x.token]+=x.weight;
      }
    }
    for(auto sum:sum_grouped) check(near(sum,5.16f),"routing/scatter weights preserved");
    fails([&]{ group_routes(all,31,8,256); });

    const std::array<std::uint8_t,7> modalities{2,1,2,0,1,0,0};
    auto order=sort_modalities(modalities);
    check(order.sorted_to_original==std::vector<std::size_t>{3,5,6,1,4,0,2},"stable modality order");
    check(order.sizes[0]==3 && order.sizes[1]==2 && order.sizes[2]==2,"modality counts");
    for(std::size_t i=0;i<modalities.size();++i)
      check(order.sorted_to_original[order.original_to_sorted[i]]==i,"inverse permutation");
    const std::array<std::uint8_t,1> wrong{3};
    fails([&]{sort_modalities(wrong);});
    // Nonuniform scales spanning multiple tile rows/columns and signed nibbles.
    constexpr std::size_t R=256,C=128,B=C/16;
    std::vector<std::uint8_t> packed(R*C/2, 0x2du); // even=+1, odd=-3
    std::vector<std::uint8_t> tiled(R*B);
    for(std::size_t rt=0;rt<R/128;++rt)
      for(std::size_t ct=0;ct<B/4;++ct)
        for(std::size_t x=0;x<32;++x)
          for(std::size_t y=0;y<4;++y)
            for(std::size_t z=0;z<4;++z) {
              const auto row=rt*128+y*32+x, block=ct*4+z;
              const auto idx=((((rt*(B/4)+ct)*32+x)*4+y)*4+z);
              tiled[idx]=std::uint8_t(56+(row+block)%7);
            }
    auto norm=normalize_nvfp4_expert(R,C,packed,tiled,2.f);
    for(std::size_t r=0;r<R;++r) for(std::size_t b=0;b<B;++b) {
      auto sf=std::uint8_t(56+(r+b)%7);
      check(norm.scales_row_major[r*B+b]==sf,"cuBLAS scale swizzle");
      check(norm.codes_low_first[r*C/2+b*8]==0xd2u,"FP4 nibble order");
      const float scale=2.f*(1.f+float(sf-56)/8.f);
      check(near(nvfp4_value(norm,r,b*16),scale),"positive nibble");
      check(near(nvfp4_value(norm,r,b*16+1),-3.f*scale),"negative nibble");
    }
    fails([&]{ normalize_nvfp4_expert(R,C,packed,tiled,0.f); });
    fails([&]{ normalize_nvfp4_expert(R,C,std::span(packed).first(2),tiled,1.f); });
    fails([&]{ nvfp4_value(norm,R,0); });
    if(argc==2) {
      // Optional real, small expert tile fixture from the upstream checkpoint.
      // Format: 128x512 high-first codes, swizzled E4M3 scales, F32 global
      // scale, then independent row-major F32 oracle values, little-endian.
      std::ifstream file(argv[1],std::ios::binary);
      check(bool(file),"cannot open real expert fixture");
      std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(file)),{});
      constexpr std::size_t r=128,c=512,qsize=r*c/2,ssize=r*c/16,offset=qsize+ssize;
      check(data.size()==offset+4+r*c*4,"real fixture byte count");
      auto read_f32=[&](std::size_t i) {
        std::uint32_t bits=std::uint32_t(data[i]) | (std::uint32_t(data[i+1])<<8) |
          (std::uint32_t(data[i+2])<<16) | (std::uint32_t(data[i+3])<<24);
        return std::bit_cast<float>(bits);
      };
      auto actual=normalize_nvfp4_expert(r,c,std::span(data).first(qsize),
        std::span(data).subspan(qsize,ssize),read_f32(offset));
      std::size_t nonzero=0; double max_diff=0;
      for(std::size_t i=0;i<r*c;++i) {
        const auto want=read_f32(offset+4+i*4);
        const auto got=nvfp4_value(actual,i/c,i%c);
        check(std::isfinite(got)&&std::isfinite(want),"nonfinite real weight");
        if(want!=0.f) ++nonzero;
        const double diff=std::abs(double(got)-want);
        max_diff=std::max(max_diff,diff);
        check(diff<=1e-7+std::abs(double(want))*1e-6,"real expert scalar mismatch");
      }
      check(nonzero>0,"real expert fixture all zeros");
      std::cout << "PASS: real NVFP4 expert tile scalar parity, values=" << r*c
                << " nonzero=" << nonzero << " max_abs_diff=" << max_diff << '\n';
    } else check(argc==1,"optional argument is one expert tile fixture");
    std::cout << "PASS: biased top-k, normalization, numerical extremes, randomized grouping, inverse modality permutation, NVFP4 scale/nibble layout, invalid inputs\n";
    return 0;
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
