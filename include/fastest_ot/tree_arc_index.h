#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <span>
#include <variant>
#include <vector>

#include "dense_bipartite_layout.h"

namespace fastest_ot {

// Sparse per-source membership of the uncapacitated simplex basis. Real arcs
// use the existing small-buffer representation; artificial arcs use flat bytes.
template <typename ArcT>
class TreeArcIndex {
 public:
  // ---- Small-buffer inline storage for real-arc entries -------------------

  struct SmallBuf {
    static constexpr int INLINE_CAP =
        (sizeof(std::vector<ArcT>) - sizeof(int8_t)) / sizeof(ArcT);
    static_assert(INLINE_CAP > 0,
                  "ArcT is too large to fit any inline entries");
    static_assert(INLINE_CAP <= 127, "INLINE_CAP overflows int8_t");
    // data first so ArcT alignment requires no leading padding;
    // int8_t size at the end keeps the struct within sizeof(std::vector<ArcT>).
    std::array<ArcT, INLINE_CAP> data{};
    int8_t size = 0;
  };
  static_assert(sizeof(SmallBuf) <= sizeof(std::vector<ArcT>),
                "SmallBuf must not exceed the size of std::vector<ArcT>");

  using Entry = std::variant<SmallBuf, std::vector<ArcT>>;

  // ---- Construction -------------------------------------------------------

  TreeArcIndex() = default;

  /**
   * @param numSources    Number of real source nodes (entries 0..numSources-1).
   * @param arcNumber     First artificial arc ID (== numSources * numTargets).
   * @param numTargets    Number of target nodes; used to recover source from
   *                      arc ID: source = arc / numTargets.
   * @param numArtificial Number of artificial arcs (allArcNum - arcNumber).
   */
  TreeArcIndex(int numSources, ArcT arcNumber, int numTargets,
               ArcT numArtificial)
      : _entries(numSources),
        _arcNumber(arcNumber),
        _numTargets(numTargets),
        _artificial(numArtificial, 0) {}

  // ---- Mutation -----------------------------------------------------------

  /**
   * @brief Insert a previously non-tree arc into the basis.
   */
  void insertTreeArc(ArcT arc) {
    if (arc >= _arcNumber) {
      assert(_artificial[arc - _arcNumber] != 1 && "arc already TREE");
      _artificial[arc - _arcNumber] = 1;
      return;
    }
    const auto src = detail::denseSourceIndex(arc, _numTargets);
    assert(!_inEntry(_entries[src], arc) && "arc already TREE");
    _addToEntry(_entries[src], arc);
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
    _removeFromEntry(_entries[src], arc);
  }

  // ---- Queries ------------------------------------------------------------

  /** @brief True if arc is in the spanning tree (STATE_TREE). */
  [[nodiscard]] bool isTree(ArcT arc) const {
    if (arc >= _arcNumber) return _artificial[arc - _arcNumber] == 1;
    const auto src = detail::denseSourceIndex(arc, _numTargets);
    return _inEntry(_entries[src], arc);
  }

  /** @brief Alias for isTree(); kept for backward compatibility. */
  [[nodiscard]] bool contains(ArcT arc) const { return isTree(arc); }

  /**
   * @brief Return a view of all TREE arcs for the given real source.
   *        The span is invalidated by any subsequent mutation.
   *        Asserts (via .at()) if src is out of range.
   */
  [[nodiscard]] std::span<const ArcT> treeArcsForSource(int src) const {
    return _spanOf(_entries.at(src));
  }

 private:
  std::vector<Entry> _entries;  // TREE arcs per real source
  ArcT _arcNumber = 0;
  int _numTargets = 0;
  std::vector<uint8_t> _artificial;  // 0=non-tree, 1=tree per artificial arc

  // ---- Internal helpers ---------------------------------------------------

  static std::span<const ArcT> _spanOf(const Entry& e) {
    return std::visit(
        [](const auto& storage) -> std::span<const ArcT> {
          using Storage = std::decay_t<decltype(storage)>;
          if constexpr (std::is_same_v<Storage, SmallBuf>)
            return {storage.data.data(),
                    static_cast<std::size_t>(storage.size)};
          else
            return {storage.data(), storage.size()};
        },
        e);
  }

  static bool _inEntry(const Entry& entry, ArcT arc) {
    for (ArcT treeArc : _spanOf(entry))
      if (treeArc == arc) return true;
    return false;
  }

  static void _addToEntry(Entry& entry, ArcT arc) {
    if (auto* sb = std::get_if<SmallBuf>(&entry)) {
      if (sb->size < SmallBuf::INLINE_CAP) {
        sb->data[sb->size++] = arc;
        return;
      }
      std::vector<ArcT> vec(sb->data.begin(),
                            sb->data.begin() + SmallBuf::INLINE_CAP);
      vec.push_back(arc);
      entry = std::move(vec);
    } else {
      std::get<std::vector<ArcT>>(entry).push_back(arc);
    }
  }

  static void _removeFromEntry(Entry& entry, ArcT arc) {
    if (auto* sb = std::get_if<SmallBuf>(&entry)) {
      for (int i = 0; i < sb->size; ++i) {
        if (sb->data[i] == arc) {
          sb->data[i] = sb->data[--sb->size];
          return;
        }
      }
      assert(false && "arc not found in SmallBuf");
    } else {
      auto& vec = std::get<std::vector<ArcT>>(entry);
      for (std::size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] == arc) {
          vec[i] = vec.back();
          vec.pop_back();
          return;
        }
      }
      assert(false && "arc not found in vector");
    }
  }
};

}  // namespace fastest_ot
