#pragma once

#include <cstddef>
#include <limits>
#include <new>

namespace fastest_ot {

template <typename T, std::size_t Alignment>
struct AlignedAllocator {
  using value_type = T;

  // Compile-time checks: standard requirements + size compatibility
  static_assert((Alignment & (Alignment - 1)) == 0,
                "Alignment must be a power of 2");
  static_assert(Alignment >= sizeof(void*),
                "Alignment must be at least pointer-sized");

  static_assert(Alignment >= alignof(T));

  // Allocator traits cannot infer rebind for the non-type alignment parameter.
  template <typename U>
  struct rebind {
    using other = AlignedAllocator<U, Alignment>;
  };

  AlignedAllocator() noexcept = default;

  template <typename U>
  AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

  [[nodiscard]] T* allocate(std::size_t n) {
    if (n == 0) return nullptr;

    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::bad_array_new_length();
    }
    return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Alignment}));
  }

  void deallocate(T* p, std::size_t) noexcept {
    ::operator delete(p, std::align_val_t{Alignment});
  }
};

template <typename T, typename U, std::size_t Alignment>
bool operator==(const AlignedAllocator<T, Alignment>&,
                const AlignedAllocator<U, Alignment>&) noexcept {
  return true;
}

}  // namespace fastest_ot
