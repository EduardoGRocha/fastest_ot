## Design History

In retrospect, most optimizations seem trivial. But these were hidden behind code complexity. The fact that this project was a clean-sheet design substantially helped, as it allowed me to drop features that made it easier to reason about correctness. What was especially surprising was how lazy mode actually turned out to be the fastest mode. Previously, one would expect on-the-fly cost computations to add overhead, but this was more than offset by the reduction in memory pressure.

The first wave of the implementation only applied simple optimizations such as using more compact data types and co-locating memory access patterns. This only marginally improved performance because the main bottleneck was by far the `findEnteringArc` function.

### Hidden Linear Access Pattern

What really unlocked optimizations was to realize that the previous `findEnteringArc` function was doing something like this.
```C++
for (size_t arcIdx{0}; arcIdx < maxIdx; ++arcIdx) {
    const auto& [srcNode, tgtNode]{arcIndexes[arcIdx]};
    const auto& cost{arcCosts[arcIdx]};
    const auto& srcPotential{potentials[srcNode]};
    const auto& tgtPotential{potentials[tgtNode]};
    
    // Compute pricing
    ...
}
```

This loop is a perfect linear scan of arc indexes, but it reads the node potentials by first resolving the arc numbers from the indexes array. However, for the dense case, it turns out that arcs are organized as:
`[{src1, tgt1}, {src1, tgt2}, {src1, tgt3}, ..., {src2, tgt1}, {src2, tgt2}, ...]`, i.e., ordered by src and target, such that the index lookup is unnecessary. The sources and targets could be computed directly from the index! Not only that, but these yielded sequential accesses into the potential arrays. The rewritten `findEnteringArc` function then becomes:

```C++
for (size_t srcNode{0}; srcNode < maxSourceNode; ++srcNode) {
    for (size_t tgtNode{0}; tgtNode < maxTargetNode; ++tgtNode) {
        const auto& cost{arcCosts[arcIdx]};
        const auto& srcPotential{potentials[srcNode]};
        const auto& tgtPotential{potentials[tgtNode]};
    }
}
```

This code can be perfectly vectorized. (Notice that it wasn't the first attempt to vectorize that piece of code, but [previous attempts](https://github.com/gokcehan/pns) used gather functions.)

After some time tuning the optimization, e.g., ensuring that loads are aligned, unrolling the loop and reducing the number of instructions, we obtained a 5- to 6-fold speedup on that function using AVX-512, and the code became memory bound.

### How lazy mode became faster than eager

After the previous optimizations, the time was now distributed such that `findEnteringArc` "only" took approx. 80% of the total runtime.

I was convinced that the performance couldn't improve any further, so I switched to tackle the memory footprint. As it turns out, the previous POT implementation was still using `O(N*M)` memory even in the lazy mode. This was because the arc indexes and flow/state matrices were still being stored. Luckily, the network simplex is a sparse problem. Of the `O(N*M)` arcs, only `O(N + M)` are part of the solution. This means that the flow and state matrices are sparse, so these could be easily replaced by a hash table. Furthermore, the arc index lookup could also be dropped for a dense problem since the index can be directly obtained from the arc number (the original LEMON code had functionality for this, but it was disabled for being "too slow").

I thought that by switching to a hash table for the flows/states and lazily computing the arc sources and targets, we would impose a high performance penalty, but it turns out that was not the case. Indeed, we observed an improvement in performance because this alleviated cache pollution. The improvement was large enough that we now use this sparse representation even in eager mode.

#### Gracefully Handling Lazy and Eager Modes in a Single Path

The next step was to switch to lazy cost computation. To use the same scan in both modes, I needed a way to get a block of costs. In eager mode, the costs come straight from the matrix. In lazy mode, we compute them into a reusable buffer just before scanning them.

The size of the buffer had a surprisingly large impact in lazy mode. I expected smaller buffers to be slower because they meant processing more blocks. Instead, the larger the buffer, the slower the code was. The smaller buffers were more likely to fit in cache, so the scan could reuse the costs we had just written. This helped explain why lazy mode could be faster even with the extra cost computation.

Another improvement brought in by the lazy mode is that with the cost matrix gone, there was less competition for cache space. The tree update operations, which are dominated by memory access latency, also improved.

### Multi-threading

The last thing to add was multi-threading support. The previous implementation relied on OpenMP's `parallel for` and has not been maintained. To have more control over how work is scheduled, we went with a custom thread pool written by Claude. The thread pool is essential to reduce the overhead of thread creation, since each thread performs very little work. As expected, this led to further performance improvement, especially for the lazy case. In lazy mode, each thread only reads and writes to its own buffer, meaning that data fully fits into L1/L2 cache and no trips to main memory are needed. In eager mode, RAM bandwidth is shared across all threads.

#### Parallelizing Potential Updates

The cost computation and arc search are clearly the main candidates for parallelization. They are also the easiest to parallelize. Once we achieved good performance there, it turned out that even tree operations became a bottleneck. These are notoriously difficult to parallelize.

It took me quite some time, but in the end I could also figure out how to parallelize tree updates, especially the potential update that has to traverse entire subtrees and update each node's potential in that tree. For that, it sufficed to split the tree into ranges and assign the update of each range to a thread. In order for this to work, we needed an extremely efficient thread pool that can dispatch work in nanoseconds. Luckily, we had such a pool readily available from the cost computation parallelization.

#### Hiding Tree Update Costs

The potential update is the only tree operation that could be efficiently parallelized. Unfortunately, the others still required serial execution. I am currently working on hiding the latency of such updates by interleaving them with background work on computing the cost buffers for the next iteration. The idea is that while tree operations are running in a single thread, the other threads start to populate their cost buffers with the next round's range to be scanned.

The threads cannot start the scan until potentials have been updated. Therefore, good synchronization is required. This significantly complicated the code, and I've left it out until I find an abstraction that can nicely handle that.

### Other Minor Improvements

After optimizing and parallelizing all the heavy steps, I turned to previously negligible steps such as tree initialization, large array allocation, max cost computation, and serialization of the resulting tree. These were quick to optimize, and the changes improved performance a bit further.

#### Every Byte Counts

With the optimizations achieved after lazy mode and parallelization, running extremely large dense instances (100K x 100K nodes and beyond) became feasible. At this scale (10 billion arcs), even storing a single bit per arc to track its state requires 1.25 GB. Luckily, we only need to track the state of arcs that are in the basis solution, which grows with the number of nodes (in this example 200K).

Upon scanning a range, we must find out which arcs are in that range and mask them out from the search. This led to another simple but effective change: if the range has no arc, we skip the masking, which saves an expensive AVX cast + scatter operation. This alone led to a 10% improvement in the arc search path.

### Quality-of-Life Improvements

Besides the performance improvements, which were the main focus, we also introduced nice quality-of-life improvements that probably make this code also the most usable optimal transport code. These include:
- The ability to run a search for only a few iterations so one can inspect how the cost converges
- The ability to pass your own function pointer from Python code to run in lazy mode
- A comprehensive benchmark and test suite in C++
- The C++ code is linked against other libraries to enable performance and correctness comparisons

See the [100K branch comparison](designs/100k-branch-benchmarks.md) for pivot
counts and phase timings with equal and fractional weights.

### What we should still try

See [network simplex ideas](designs/network-simplex-ideas.md) for a cycle-length
pricing experiment, callbacks, solution checks, adaptive pricing, warm starts,
capacities, lower bounds and general flow networks.

The underlying algorithm is a simplex method for which a lot of research was devoted. It is already quite efficient, requiring very few iterations compared to the number of arcs. Therefore, after much attempt, I am convinced that any improvements should come from improving the implementation.

- Look into Gökçehan Kara’s [parallel network simplex implementation (PNS)](https://github.com/gokcehan/pns). Compare his
  [pricing experiments](https://doi.org/10.1002/cpe.6659) with the same
  stored routes, worker count and block budget. Measure time per priced arc,
  synchronization time and total pivots separately.
- Pad the cost matrix such that rows are multiples of 64
  - Avoid masked loads, avoids unaligned loads and makes it easier to compute src/tgt indices given an arc's index
- Use floats to store the costs
  - Previous attempts to switch all value types to floats (including supply, demands and flows) resulted in numerical instability issues.
  - My understanding (without experimenting) is that the problem is most severe for the potentials/flows since these are constantly updated, causing rounding errors to accumulate
  - We could still try to store only the costs as floats and keep the rest as doubles.
    This might still have problems with numerical stability, but could be a trade-off between performance and accuracy
- Fuse the cost computation with arc search for the lazy mode
  - Currently, findEnteringArc works by computing costs in thread-local buffers, followed by scanning these costs for the best arc, causing unnecessary load/stores from memory
    - These are not too bad since the local buffers fit into L1 cache, but we could get even faster by directly keeping costs in registers


### Ideas that were tried and rejected

- Off-the-shelf thread pool: much slower than the custom pool.
- Asynchronous cost prefetching with worker-specific scheduling: discarded after experimentation.
- findEnteringArc returns a list of candidate arcs instead of just one.
  - This didn't work because after pivoting the tree, many candidate arcs were invalidated
- Store the depth of nodes to speed up finding the lowest common ancestor
  - This sped up the LCA computation, but not enough to compensate the overhead added to pivot
- Use a heuristic that favor smaller (meaning, touching less nodes) tree updates
  - Tried selecting the arc (u, v) such that `max(succNum(u), succNum(v))` is minimized without success
- Use a pricing function that favors smaller (meaning, touching less nodes) tree updates
  - Tried using Devex pricing without success. It turns out that updates are already relatively small
  - For a 100K x 100K problem instance, an update touches only 400 entries on average and takes 5us each
  - Therefore, the best hope for speeding up the tree updates is to perform fewer of them

