#pragma once

/// \file xpool/devkit/timeline/graphcontext.hpp
/// \brief Observation-only graph context passed to device launches.

#include <cstdint>
#include <memory>

#include <cuda/atomic>
#include <cuda_runtime_api.h>

#include <xpool/devkit/timeline/contract.hpp>
#include <xpool/devkit/timeline/view.hpp>
#include <xpool/macros.hpp>

namespace xpool::devkit::timeline {
class MemoryBudget;

/// Graph identity copied into local Transport evidence.
struct GraphExecutionFact {
  std::uint64_t owner = 0;
  std::uint64_t execution = 0;
  std::uint64_t graph_template = 0;
};

/// Device slot written and retired on its owning execution Stream.
struct GraphContextSlot {
  GraphExecutionFact graph{};
  std::uint64_t generation = 0;
};

/// A launch must still match the generation installed for this execution.
struct GraphContextRef {
  const GraphContextSlot *slot = nullptr;
  std::uint64_t generation = 0;
  std::uint64_t *admitted = nullptr;

  XPOOL_HOST_DEVICE_FN GraphExecutionFact resolve() const noexcept {
    if (!slot)
      return {};
    if (admitted && cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>{*admitted}.load(
                        cuda::memory_order_acquire) != generation)
      return {};
    return slot->generation == generation ? slot->graph : GraphExecutionFact{};
  }
};

/// Bounded owner for a process's SGLang Device contexts.
class GraphContexts {
public:
  virtual ~GraphContexts() = default;
  virtual void activate() = 0;
  virtual bool begin(std::uint64_t owner, std::uint64_t execution, std::uint64_t graph_template, GraphPhase phase,
                     GraphMode mode, BufferView source) = 0;
  virtual void end(std::uint64_t execution) = 0;
  virtual void cancel(std::uint64_t execution) noexcept = 0;
  /// Close submission and poll all previously enqueued Context users before Source retirement.
  virtual bool drained() = 0;
  virtual void retire() = 0;
};

/// Create the pool before execution and charge both shared collection budgets.
std::shared_ptr<GraphContexts> prepare_graph_contexts(std::shared_ptr<MemoryBudget> host,
                                                      std::shared_ptr<MemoryBudget> device, int ordinal,
                                                      std::uint64_t producer, std::size_t capacity);

/// Return the context only for launches on the active Host call's Stream.
GraphContextRef current_graph_context(cudaStream_t stream) noexcept;

} // namespace xpool::devkit::timeline
