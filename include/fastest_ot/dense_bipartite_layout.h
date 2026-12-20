#pragma once

#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace fastest_ot {

// Coordinates within the matrix. Each axis is numbered from zero.
struct ArcCoordinates {
  uint64_t sourceIndex;
  uint64_t targetIndex;
};

namespace detail {

template <typename ArcIndex, typename ColumnCount>
[[nodiscard]] constexpr auto denseSourceIndex(ArcIndex arcIndex,
                                              ColumnCount numTargets) noexcept {
  return arcIndex / numTargets;
}

template <typename ArcIndex, typename ColumnCount>
[[nodiscard]] constexpr ArcCoordinates denseArcCoordinates(
    ArcIndex arcIndex, ColumnCount numTargets) noexcept {
  return {static_cast<uint64_t>(denseSourceIndex(arcIndex, numTargets)),
          static_cast<uint64_t>(arcIndex % numTargets)};
}

}  // namespace detail

// Dense row-major numbering only. Other graph layouts belong to other solvers.
template <typename NodeType, typename ArcType>
class DenseBipartiteLayout {
 public:
  // Node IDs share one space, with target nodes following the sources.
  struct NodeEndpoints {
    NodeType sourceNode;
    NodeType targetNode;
  };

  DenseBipartiteLayout(NodeType sources, NodeType targets)
      : sources_(sources), targets_(targets) {
    if (sources <= 0 || targets <= 0) {
      throw std::invalid_argument("source and target counts must be positive");
    }
    const auto nodes = uint64_t(sources) + uint64_t(targets);
    if (nodes + 2 > uint64_t(std::numeric_limits<NodeType>::max())) {
      throw std::invalid_argument(
          "node index type cannot represent artificial root");
    }
    const auto arcLimit = uint64_t(std::numeric_limits<ArcType>::max());
    if (nodes >= arcLimit || uint64_t(sources) > (arcLimit - nodes) / targets) {
      throw std::invalid_argument(
          "arc index type cannot represent artificial arcs");
    }
  }

  [[nodiscard]] NodeType numSources() const noexcept { return sources_; }
  [[nodiscard]] NodeType numTargets() const noexcept { return targets_; }
  [[nodiscard]] NodeType nodeCount() const noexcept {
    return sources_ + targets_;
  }
  [[nodiscard]] ArcType realArcCount() const noexcept {
    return static_cast<ArcType>(sources_) * targets_;
  }
  [[nodiscard]] static NodeType invalidNode() noexcept {
    return std::numeric_limits<NodeType>::max();
  }
  [[nodiscard]] static ArcType invalidArc() noexcept {
    return std::numeric_limits<ArcType>::max();
  }
  [[nodiscard]] ArcCoordinates coordinates(ArcType arcIndex) const noexcept {
    assert(arcIndex < realArcCount());
    return detail::denseArcCoordinates(arcIndex, targets_);
  }

  [[nodiscard]] NodeEndpoints endpoints(ArcType arcIndex) const noexcept {
    const auto [sourceIndex, targetIndex] = coordinates(arcIndex);
    return {static_cast<NodeType>(sourceIndex),
            static_cast<NodeType>(targetIndex + sources_)};
  }

 private:
  NodeType sources_;
  NodeType targets_;
};

}  // namespace fastest_ot
