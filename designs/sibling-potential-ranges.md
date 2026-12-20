# Parallel subtree potential updates

The sequential version walks the moved subtree and updates each node on the
caller. The parallel version skips whole subtrees when their sizes fit the
current range, then dispatches disjoint ranges whose workers visit each node
once. It targets at least 8,192 nodes per range and keeps subtrees smaller
than 16,384 nodes sequential.

On the saved 100K × 100K lazy 2D Euclidean instance (GCC 14.3 Release, native
optimization, 16 logical CPUs), both configurations used parallel pricing
in the normal solve.

| Measurement | Sequential updates | Parallel sibling ranges |
| --- | ---: | ---: |
| Fixed-pivot replay wall time | 17.982 s | 10.856 s |
| Potential updates within replay | 11.280 s | 4.188 s |
| Normal solver loop wall time | 45.749 s | 38.288 s |
| Potential updates within normal solve | 11.969 s | 4.518 s |

The replay runs the same 3,555,421 recorded pivots and verifies the final
solver state. Normal solves can choose different pivots. All solves matched
the stored objective.
