#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace tela::models::magi2 {

inline int lookahead_banks(int heads, int total_heads, int experts_per_head, bool streamed_group) {
  if (!heads) return 0;
  if (heads < 0 || heads > total_heads || !streamed_group || experts_per_head <= 0 ||
      experts_per_head > std::numeric_limits<int>::max() / heads)
    throw std::invalid_argument("magi2 lookahead needs valid heads, grouped layer cache and prefetch");
  return heads * experts_per_head;
}

struct ExpertSpan {
  std::size_t begin, end;
};

struct ExpertRows {
  std::size_t begin;
  int n, base, padded;
};

// Each packed row has its own scales. Give a busy expert the unused space
// of its neighbours while retaining one descriptor per expert and round.
// Fixed-stride gather/scatter still needs a separate chunk for each expert.
inline int next_expert_round(std::span<ExpertSpan> remaining, std::span<ExpertRows> jobs,
                             int chunk, bool packed) {
  if (remaining.size() > jobs.size() || jobs.empty() || jobs.size() > 32 || chunk < 1 ||
      chunk > std::numeric_limits<int>::max() / int(jobs.size()) || (packed && chunk % 4))
    throw std::invalid_argument("magi2 invalid expert round geometry");
  const int capacity = int(jobs.size()) * chunk;
  int used = 0;
  for (std::size_t j = 0; j < remaining.size(); ++j) {
    auto& span = remaining[j];
    if (span.begin > span.end) throw std::invalid_argument("magi2 reversed expert span");
    const int room = packed ? capacity - used : chunk;
    const int n = int(std::min<std::size_t>(span.end - span.begin, room));
    const int padded = packed ? (n + 3) & ~3 : n;
    jobs[j] = {span.begin, n, packed ? used : int(j) * chunk, padded};
    span.begin += n;
    used += padded;
  }
  return used;
}

}  // namespace tela::models::magi2
