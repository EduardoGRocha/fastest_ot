#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

#include "costs.h"
#include "dense_bipartite_layout.h"

namespace fastest_ot {

// A solver arc ID and the lane used to mask it in its source row.
template <typename ArcT>
struct PricedArc {
  ArcT id;
  uint32_t position;
};

// Sparse per-source membership of the uncapacitated simplex basis. Real arcs
// use the existing small-buffer representation; artificial arcs use flat bytes.
template <typename ArcT>
class TreeArcIndex {
  // Stored positions fit in 32 bits even when arc IDs need 64 bits.
  using Position = uint32_t;

 public:
  // ---- Small-buffer inline storage for real-arc entries -------------------

  struct SmallBuf {
    static constexpr int INLINE_CAP =
        (sizeof(std::vector<Position>) - sizeof(int8_t)) / sizeof(Position);
    static_assert(INLINE_CAP > 0,
                  "Position is too large to fit any inline entries");
    static_assert(INLINE_CAP <= 127, "INLINE_CAP overflows int8_t");
    // data first so Position alignment requires no leading padding;
    // int8_t size at the end keeps the struct within
    // sizeof(std::vector<Position>).
    std::array<Position, INLINE_CAP> data{};
    int8_t size = 0;
  };
  static_assert(sizeof(SmallBuf) <= sizeof(std::vector<Position>),
                "SmallBuf must not exceed the size of std::vector<Position>");

  using Entry = std::variant<SmallBuf, std::vector<Position>>;

  // ---- Construction -------------------------------------------------------

  TreeArcIndex() = default;

  /**
   * @param numSources    Number of real source nodes (entries 0..numSources-1).
   * @param arcNumber     First artificial arc ID (== numSources * numTargets).
   * @param numTargets    Number of target nodes; used to recover source from
   *                      arc ID: source = arc / numTargets.
   * @param numArtificial Number of artificial arcs (allArcNum - arcNumber).
   * @param costs Borrowed for CSR position-to-column lookups during pivots.
   */
  TreeArcIndex(int numSources, ArcT arcNumber, uint32_t numTargets,
               ArcT numArtificial, const CostKernel* costs = nullptr)
      : _columns(costs && costs->hasExplicitColumns() ? costs : nullptr),
        _entries(numSources),
        _arcNumber(arcNumber),
        _numTargets(numTargets),
        _artificial(numArtificial, 0) {}

  // ---- Mutation -----------------------------------------------------------

  /**
   * @brief Insert a previously non-tree arc into the basis.
   */
  void insertTreeArc(ArcT arc) {
    if (arc >= _arcNumber) {
      assert(!_artificial[arc - _arcNumber] && "arc already TREE");
      _artificial[arc - _arcNumber] = 1;
      return;
    }
    if (_columns)
      throw std::invalid_argument("CSR insertion needs a row position");
    insertTreeArc(arc, static_cast<uint32_t>(arc % _numTargets));
  }

  // Pricing and warm start already know the stored position of the winner.
  void insertTreeArc(ArcT arc, uint32_t position) {
    const auto row = detail::denseSourceIndex(arc, _numTargets);
    assert(arc < _arcNumber);
    assert(!_columns || position < _columns->rowColumns(row).size());
    assert((_columns ? _columns->rowColumns(row)[position] : position) ==
           arc % _numTargets);
    assert(!isTree(arc));
    _addToEntry(_entries[row], position);
  }

  /**
   * @brief Remove an arc from the basis. Arc must currently be TREE.
   */
  void eraseTreeArc(ArcT arc) {
    if (arc >= _arcNumber) {
      assert(_artificial[arc - _arcNumber] == 1 && "arc not TREE");
      _artificial[arc - _arcNumber] = 0;
      return;
    }
    const auto src = detail::denseSourceIndex(arc, _numTargets);
    const auto lane = _entryIndex(src, arc % _numTargets);
    assert(lane.has_value());
    _eraseAt(_entries[src], *lane);
  }

  // ---- Queries ------------------------------------------------------------

  /** @brief True if arc is in the spanning tree (STATE_TREE). */
  [[nodiscard]] bool isTree(ArcT arc) const {
    if (arc >= _arcNumber) return _artificial[arc - _arcNumber] == 1;
    const auto src = detail::denseSourceIndex(arc, _numTargets);
    return _entryIndex(src, arc % _numTargets).has_value();
  }

  /** @brief Alias for isTree(); kept for backward compatibility. */
  [[nodiscard]] bool contains(ArcT arc) const { return isTree(arc); }

  /**
   * @brief Return row-local positions (dense columns or CSR offsets) of tree
   * arcs. The span is invalidated by any subsequent mutation. Asserts (via
   * .at()) if src is out of range.
   */
  [[nodiscard]] std::span<const Position> treePositionsForSource(
      int src) const {
    return _spanOf(_entries.at(src));
  }

 private:
  // The solver owns the kernel for the entire lifetime of this index.
  const CostKernel* _columns = nullptr;
  std::vector<Entry> _entries;  // TREE arcs per real source
  ArcT _arcNumber = 0;
  uint32_t _numTargets = 0;
  std::vector<uint8_t> _artificial;  // 0=non-tree, 1=tree per artificial arc

  // ---- Internal helpers ---------------------------------------------------

  static std::span<const Position> _spanOf(const Entry& e) {
    return std::visit(
        [](const auto& storage) -> std::span<const Position> {
          using Storage = std::decay_t<decltype(storage)>;
          if constexpr (std::is_same_v<Storage, SmallBuf>)
            return {storage.data.data(),
                    static_cast<std::size_t>(storage.size)};
          else
            return {storage.data(), storage.size()};
        },
        e);
  }

  std::optional<size_t> _entryIndex(size_t row, uint32_t column) const {
    const auto positions = _spanOf(_entries[row]);
    const auto columns = _columns ? _columns->rowColumns(row) : CsrIndices{};
    for (size_t i = 0; i < positions.size(); ++i) {
      const auto pos = positions[i];
      if ((_columns ? columns[pos] : pos) == column) return i;
    }
    return std::nullopt;
  }

  static void _addToEntry(Entry& entry, Position position) {
    if (auto* sb = std::get_if<SmallBuf>(&entry)) {
      if (sb->size < SmallBuf::INLINE_CAP) {
        sb->data[sb->size++] = position;
        return;
      }
      std::vector<Position> vec(sb->data.begin(),
                                sb->data.begin() + SmallBuf::INLINE_CAP);
      vec.push_back(position);
      entry = std::move(vec);
    } else {
      std::get<std::vector<Position>>(entry).push_back(position);
    }
  }

  static void _eraseAt(Entry& entry, size_t i) {
    if (auto* small = std::get_if<SmallBuf>(&entry)) {
      small->data[i] = small->data[--small->size];
    } else {
      auto& positions = std::get<std::vector<Position>>(entry);
      positions[i] = positions.back();
      positions.pop_back();
    }
  }
};

}  // namespace fastest_ot
