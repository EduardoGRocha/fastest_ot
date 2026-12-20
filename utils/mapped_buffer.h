#ifndef FASTESTOT_MAPPED_BUFFER_H
#define FASTESTOT_MAPPED_BUFFER_H

#include <cstddef>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

template <typename T>
struct MappedBuffer {
  T* data = nullptr;
  size_t count = 0;
  size_t mapped_size = 0;

  MappedBuffer(T* d = nullptr, size_t c = 0, size_t m = 0)
      : data(d), count(c), mapped_size(m) {}

  ~MappedBuffer() { _unmap(); }

  MappedBuffer(MappedBuffer&& other) noexcept :
      data(other.data), count(other.count), mapped_size(other.mapped_size) {
    other.data = nullptr;
  }

  MappedBuffer& operator=(MappedBuffer&& other) noexcept {
    if (this != &other) {
      _unmap();
      data = other.data;
      count = other.count;
      mapped_size = other.mapped_size;
      other.data = nullptr;
    }
    return *this;
  }

  MappedBuffer(const MappedBuffer&) = delete;
  MappedBuffer& operator=(const MappedBuffer&) = delete;

 private:
  void _unmap() noexcept {
    if (data == nullptr) return;
#if defined(_WIN32)
    UnmapViewOfFile(data);
#else
    munmap(data, mapped_size);
#endif
  }
};

#endif  // FASTESTOT_MAPPED_BUFFER_H
