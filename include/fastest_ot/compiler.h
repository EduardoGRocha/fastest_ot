#pragma once

#if defined(_MSC_VER)
#define FASTEST_OT_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FASTEST_OT_RESTRICT __restrict__
#else
#define FASTEST_OT_RESTRICT
#endif
