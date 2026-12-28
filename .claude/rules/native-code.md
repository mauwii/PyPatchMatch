---
paths:
  - "patchmatch/csrc/**"
  - "CMakeLists.txt"
  - "examples/cpp_example.cpp"
---

# Native code

The comments in the code explain how it works; this lists the invariants. Before you
change the algorithm, read `.claude/skills/fill-quality/rejected.md`: the alternatives
that were measured and rejected.

## Invariants

- ctypes releases the GIL, so inpaintings run concurrently
  (`test_concurrent_inpaint_is_deterministic`). Keep all mutable state per call or per
  thread, so that a fill depends only on its input and the seed. `random_int` stays
  `engine() % n` instead of `std::uniform_int_distribution`, which gives the same
  sequence on every platform.
- The pixel loops run on OpenCV's thread pool through `parallel_for` (`parallel.h`,
  #120), and a fill does not depend on the number of threads
  (`test_fill_does_not_depend_on_threads` in the unit, e2e and property tests). A
  parallel body never calls `random_engine()`: the pool threads have unseeded engines,
  so the calling thread draws the numbers in scan order. It writes only its own
  pixels and reads nothing that the same loop writes. The caches that `compute_features`
  and `compute_hole_sums` fill on first use are computed before the loop, on the copies
  that it reads (`NearestNeighborField::prepare`). Every sum gets its terms in the
  sequential order, because `-ffast-math` changes the result of another one: the bands
  of `cast_votes` cast the patches in the order of the pixels.
- A pass of `minimize` runs its tiles along the anti-diagonals and gives the result of
  the sequential pass only as long as a pixel reads no links but those of its two
  predecessors, whether it searches is known before the pass reaches it (only the pixel
  changes its own distance), and every search draws two numbers per radius: `_draw`
  draws them beforehand, in scan order. A search that draws a varying count would need
  another way to keep the fills.
- Only the holes change, and the colors under the holes and under `global_mask` do not
  influence the fill (`assert_filled`, `assert_plausible_fill`,
  `test_colors_under_the_holes_do_not_matter`,
  `test_colors_under_global_mask_do_not_matter`).
- Every distance metric returns an int in `[0, PatchDistanceMetric::kDistanceScale]`,
  because the distance indexes `distance2similarity`. The table is zero from 10 % of the
  scale on, which a patch reaches with about 10 % of masked pixels or pixels outside the
  image: such patches cast no votes.

## OpenCV and library size

- The release wheels link a static, core-only OpenCV (`scripts/build_opencv.py`). Use
  plain pixel loops instead of `cv::Mat` matrix expressions such as `a == b` or
  `m1 | m2`: they pull OpenCV's expression module, and with it `FileStorage`, PCA and
  `SparseMat`, into the library (about 40 % larger).
- On Windows the library uses the static MSVC runtime of that OpenCV, whose stderr
  pytest's `capfd` does not capture, so tests of native output run in a subprocess
  (`test_set_verbose_prints_progress`).
