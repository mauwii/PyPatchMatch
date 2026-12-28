---
name: fill-quality
description: Compare the fills of the inpainting with those of the library of main using scripts/evaluate_inpainting.py. Use for every change to the algorithm in patchmatch/csrc, before judging whether it improves the fills or claiming that a speed-up leaves them byte-identical.
---

# Fill quality

[rejected.md](rejected.md) lists the alternatives that were measured and rejected; read
it before changing the algorithm, and add what you reject.

Fill quality (`scripts/evaluate_inpainting.py`, its docstring explains the cases and the
columns):

```sh
uv run --no-sync python scripts/evaluate_inpainting.py --baseline <library of main>
uv run --no-sync python scripts/evaluate_inpainting.py --patch-size 15 --seeds 1 \
    --cases forest,brick
```

- For `--baseline`, build the library of `main` outside the checkout:

  ```sh
  mkdir -p /tmp/main-lib
  git archive main CMakeLists.txt patchmatch/csrc | tar -x -C /tmp/main-lib
  cmake -S /tmp/main-lib -B /tmp/main-lib/build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/main-lib/build   # libpatchmatch.so, .dylib or patchmatch.dll
  ```

- A speed-up has to keep the fills byte-identical; the column `fills` reports it per
  case, and a few seeds suffice. Time it with `--jobs 1`: the parallel processes slow
  each other down.
- Judge a change of the fills on all cases with 10 seeds (`--seeds 10`) and patch sizes
  3, 7 and 15: the mean error of brick varied from 10.2 to 12.5 between sets of 3 seeds,
  and fixes for one image regressed others before. Look at the fills in
  `examples/images/evaluation.html`, which every run overwrites, including the worst
  seed of each case, and read the geometric means below the table.
- Tune on seeds 0 to 9, then confirm the gain with `--first-seed 10 --holdout 3`: seeds
  and random holes that nothing was tuned on.
- `examples/images/local/` is for your own images, which the script adds as object
  removals; never commit them, nor `evaluation.html`, which embeds them.
- The workflow `Fill quality` compares every PR that changes the native code with its
  base branch (job summary, artifact `evaluation-3.html`), and every release with the
  last stable one, in one job per patch size: 10 seeds for 3 and 7, 5 for 15 (about
  25 minutes); a report, not a gate.
