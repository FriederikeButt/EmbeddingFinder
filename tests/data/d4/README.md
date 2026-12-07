# Reference embeddings with escape distance 4 and 5

Embeddings from earlier research runs, stored in schema `embedfind.embedding/2`. The tests check that `verify`
reproduces the numbers in `expected_d4.json`. These numbers were computed independently of embedfind and frozen; never
edit them to make a test pass. Escape pairs are (Z errors, X errors).

| file | case | d_t |
|---|---|---|
| AC1.json | [[19,1,5]] × 1 in tcc6 [[72,4,8]] | 4 |
| AC2.json | [[19,1,5]] × 2 in r381 [[78,6,8]], all \|+̄⟩ | 4 |
| AC2_annt.json | AC2 read from an annealer state file (same roles) | 4 |
| AC3.json | [[19,1,5]] × 3 in r381, one \|0̄⟩ spectator | 4 |
| AC4.json | [[19,1,5]] × 1 in cp70 [[70,6,8]] with stored readouts (4 X-type, 1 Z-type) | 4 |
| AC4_near.json | cp70 near miss: one harmful weight-3 X error | 4 |
| AC5_near.json | [[25,1,4]] × 1 in tcc6, near miss, W escape (3, 2) | 4 |
| AC7.json | [[19,1,5]] × 1 in tcc9 [[162,4,12]], escape 5 | 5 |

Conventions:
- cc19 ([[19,1,5]]): label = position + 1, positions as in `inner_codes.cc19()`.
- usc(4) ([[25,1,4]]): vertex (i, j) → grid (2i, 2j), face (r1, r2) → (2r1+1, 2r2+1).
- GHZ letters of the annealer state files are read as written (GX → X-GHZ |+++⟩+|−−−⟩, GZ → Z-GHZ |000⟩+|111⟩).
