# RX 7900 XTX, Windows 11, HIP SDK 6.4: measured numbers (2026-12-02)

Everything here was measured on this machine, not read from another report. The engine is
`GodGMN/tintero` at `pr60` (`3cf039db`), which is upstream `0e4639c4` plus PR #60, plus the preset
and test fixes described at the end.

## Setup

| item | value |
| --- | --- |
| GPU | RX 7900 XTX 24 GB, gfx1100, eGPU over OCuLink |
| OS / toolchain | Windows 11, HIP SDK 6.4 (clang 20), MSVC BuildTools 18 |
| model | `Inkling-2-Mini-UD-Q4_K_XL-old.gguf`, 16.42 GiB, arch `inkling2`, 48 visits a token |
| experts | NVFP4 on layers 0-19, Q8_0 on 20-23 (verified by reading the GGUF tensor types) |
| drafter | `incoai/Inkling-2-Mini-DFlash2` `model.safetensors`, 989,975,616 bytes |
| KV | `fp8`; `fp4` and `fp4-global` also measured |
| settings | `docs/inkling2-mini/local-xtx.json` in this tree |

The engine builds against HIP SDK 6.4, not only the ROCm 7.2 the README names. Two things had to be
right: `include/strata/hip_compat/cublas_v2.h` already defines `HIPBLAS_V2` for ROCm 6.x, and the
argument is `--chunk`, not `--prefill`.

## Prefill and decode by prompt depth

`tools/ik2_bench.py --report`, one warmup then three repeats, 129 generated tokens, `--chunk 1024`,
`--ctx 65536`, `IK2_KV=fp8`, the preset environment below.

| prompt tokens | prefill tok/s | decode tok/s |
| ---: | ---: | ---: |
| 512 | 2,216 | 272.3 / 98.3 / 98.3 |
| 4,096 | 3,301 | 274.7 / 150.4 / 170.2 |
| 32,768 | 2,967 | 77.6 / 82.7 / 81.1 |

The 512 and 4,096 decode columns scatter by 2.8x across three repeats of the same run while prefill
holds to 1 %. That is the drafter, not the GPU: the accept rate on a five-token anchor depends on
what the first tokens happen to be, and one bad anchor costs every window after it. The 32,768 row
is stable because a real prompt gives the drafter context to work from. Treat the short-prompt
decode as a best case, not a rate.

## Where the preset environment matters

The shipped `docs/inkling2-mini/ik2-mini-gfx1100.json` carries 25 settings and the MTP preset two
more. Running without them costs a third of the speed:

| | plain AR | + DFlash2 | accept |
| --- | ---: | ---: | ---: |
| no environment set | 92 | 177-188 | 4.62 tokens a window |
| the shipped gfx1100 + MTP environment | **113** | **200 / 230 / 203** | **6.47** |

`IK2_DRAFT_WIDTH=8` is what moves the accept rate; the rest of the preset is prefill and decode
kernel selection.

## Real tasks, not synthetic prompts

Through `serve/server.py`, `temperature 0.6`, `reasoning_effort none`, 400 max tokens:

| task | tokens | tok/s | llama.cpp on the same box |
| --- | ---: | ---: | ---: |
| code generation | 400 | **152.3** | 96.4 |
| code explanation | 390 | **140.0** | 96.4 |
| prose | 91 | **91.0** | 79.2 |
| Chinese | 222 | **92.1** | 67.2 |
| long-text summary | 69 | **79.3** | 77.0 |
| mean | | **110.9** | 83.2 |

`reasoning_effort: none` is required for any of this. Left at the default the model spends the whole
budget thinking and `content` comes back empty: a 900-token request returned 3,244 characters of
`reasoning_content` and nothing else.

## Real long prompts

The same tasks with the prompt filled to depth, 256 generated tokens. Prefill rate is from a
16-token run on the same prompt, decode is the difference:

| prompt tokens | prefill tok/s | decode tok/s |
| ---: | ---: | ---: |
| 10,956 | 3,016 | 110.8 |
| 43,716 | 2,618 | 137.3 |
| 174,792 | 1,586 | 96.6 |

This is the number that matters for document work, and it is far below the short-prompt figures.
The eight full-attention visits read the whole KV once a token, so decode at 175k is 3x slower than
at 11k while the prompt read is only 2x slower.

## PR #60: what it gives, and the two defaults to turn off

PR #60 is measured on this exact card and OS by its author. Reproduced here with the author's own
conditions (`IK2_KV=fp4-global`, `IK2_PAGED_KV=1`, `--chunk 512`, short prompt, 128 generated):

| context | PR #60 reports | measured here |
| ---: | ---: | ---: |
| 4,096 | 333.2 | 295.4 / 283.4 |
| 32,768 | 299.5 | 301.6 / 298.1 |

32k matches to 0.5 %; 4k is 11 % short, which is plausible for a power-limited card. The claim
holds. Note the conditions: a short prompt on a grown context leaves most of the KV empty, which is
why these sit above the real long-prompt table above. Both are correct, they answer different
questions.

Two of its defaults cost more than they give, both measured at 256 generated tokens:

| switch | on | off |
| --- | --- | --- |
| `IK2_SPEC_SUFFIX` | 3.92 tokens a window, 211.9 / 218.8 tok/s | **7.29, 278.6 / 305.7** |
| `IK2_Q8_FDOT2` | 220.3 / 220.2 tok/s, `ik2_kernels_test` **723 ok / 3 FAIL** | 206.6 / 216.0, **726 ok / 0 FAIL** |

The suffix index is described as fast-skipping DFlash2 on strong matches; here it halves the accept
rate. `fdot2` accumulates through `v_dot2_f32_f16`, so `short Q8 tensor-core tile` and
`rdna3_q8_tile_qkv_sep` land 1.6e-4 off against a 2e-6 tolerance. PR #60 calls the series 100 %
lossless; that holds for the paths it tested but not for the Q8 tile.

The one switch that is a straight win is `IK2_DF2_SCREEN=1` (278.6 to 305.7 tok/s at the same
accept rate), and `IK2_KV_SLABS=1` with a 32k slab is what keeps a 262144 context from allocating its
whole KV up front: 0.66 GiB initial, 2.16 GiB once filled.

PR #60 also leaves `tests/ik2_kernels_test.cu` calling `k::sparse_decode` without the `Fp8KvLayout`
argument its first commit added, so the test target does not compile. Fixed here.

## The preset this tree ships

`docs/inkling2-mini/local-xtx.json`: the shipped gfx1100 environment, plus `IK2_DRAFT_WIDTH=8` and
`IK2_DRAFT_CTX=65536` from the MTP preset, plus:

```
IK2_SPEC_SUFFIX=0     # PR #60 default costs 46 % of the accept rate here
IK2_Q8_FDOT2=0        # PR #60 default is not lossless and is worth 2-6 %
IK2_DF2_SCREEN=1      # the one straight win, +10 %
IK2_KV_SLABS=1
IK2_KV_SLAB_TOK=32768
```

## Against llama.cpp on the same machine

Same card, same model, `llama.cpp-inkling2-amd` with DFlash2 (`-fa 1 -ub 1536 --spec-draft-n-max 3
--temp 0.6`, `q8_0` K / `q4_0` V above 131072):

| | tintero | llama.cpp |
| --- | ---: | ---: |
| short prompt, repeating token ids | **293-308** | 89.4 |
| short prompt, real prompt | 105-204 | 89.4 |
| real tasks, mean | **110.9** | 83.2 |
| prefill at 4k | 3,301 | 3,831 |
| real long prompt decode at 175k | 96.6 | 76.8 (at 196k) |

Prefill is the one column llama.cpp wins. Everything else is tintero's, by 26 % on real long
documents and by 3x on a repeating token stream.

The 293-308 row is a repeating token id sequence, which is the drafter's best case; on a real prompt
the same binary measured 105 to 204 across three runs of one request. See the next section.

## Two things that looked like engine problems and were not

### A 2x "server is slower than the CLI" gap that was a measurement error

At one point the server measured 162 tok/s and the CLI 300, which looked like the HTTP layer costing
half the throughput. It does not. The two runs differed in three ways at once: the CLI run used
`--ctx 8192` against the preset's 262144, a different token id sequence, and the server process was
still running.

A second engine cannot run beside the first on this card. tintero wants about 15 GiB; with a server
already resident the second process pages to shared memory, and the tell is in the window timings:

| | a window | a plain token |
| --- | ---: | ---: |
| both processes resident | 78.7 ms | 24.1 ms |
| only one process | 26.7 ms | 9.4 ms |

`Get-Counter '\GPU Adapter Memory(*)\Shared Usage'` showed 0.6 GB in use, which is the paging. Stop
the server before any CLI measurement.

Measured properly, the CLI and the server land in the same range (105 to 204 for the CLI, 140 to 177
for the server on the same request), and the spread inside each is wider than the difference between
them. `stream: true` against `stream: false` measured 160.9 and 139.9 in one round and 171.7 and 177.0
in the next, which is the same story. The server layer is not the cost.

### The 2.8x decode spread is the drafter, not the GPU

`plain token` holds at 9.1 to 9.4 ms across runs while the total moves from 105 to 204 tok/s. The
target model is steady; what moves is how many drafts the DFlash2 drafter gets accepted, which
depends entirely on the token sequence. A repeating id stream accepts 7.29 tokens a window, a real
code prompt around 4, and one bad anchor costs every window after it because each window starts from
the previous accepted token.

This is why every table in this file gives three repeats, and why the short-prompt rows should be
read as a best case rather than a rate.

## Multi-stream: the engine drops the drafter when a second conversation arrives

Measured through the server with four different prompts, 256 generated each, greedy. The first
table is the behaviour before the engine learned to skip drafting: aggregate throughput fell as
concurrency rose, because batched speculation on HIP verifies each slot's window without sharing
expert reads, so four slots cost nearly four times the expert traffic (issue #37).

| | `IK2_BATCH=1` | `IK2_BATCH=4`, drafting on every slot |
| --- | ---: | ---: |
| 1 concurrent | 162.3 | 140.2 |
| 2 concurrent | 136.7 | 112.6 |
| 4 concurrent | 120.9 | **108.2** |

`IK2_BATCH=4` now leaves the drafter to the single-conversation case and decodes plainly as soon as
two or more conversations are active (`src/ik2/ik2_batch_serve.cuh`, `multi_no_draft`). Same preset,
same drafter loaded, `IK2_BATCH=4`:

| | 1 concurrent | 4 concurrent |
| --- | ---: | ---: |
| `IK2_SPEC_MULTI=1` (draft always) | 119.2 | 105.8 |
| default (drop the drafter) | 126.1 | **149.5** |

Four conversations gain 41 % and the single one does not lose. `IK2_SPEC_MULTI=1` restores the old
behaviour. With no drafter loaded nothing changes.

One preset covers both: `docs/inkling2-mini/local-xtx.json` with `IK2_BATCH` set to the conversation
count. A second preset that left the drafter out by hand is gone, because the engine now makes that
decision per step rather than per configuration.

One thing to expect: with `IK2_BATCH=4` the engine divides `--max-context` by the slot count, so
`/health` reports 65536 for a 262144 configuration. That is the per-slot figure, not a cap on the
total.

## Fork survey

Every fork of `GodGMN/tintero` was fetched and diffed against `origin/main` at `b171b533`. GitHub
lists five:

| fork | branch | Commits ahead of upstream |
| --- | --- | ---: |
| `krescent/tintero` | `main` | 0 |
| `JoseCarlosGarcia95/tintero` | `main` | 0 (only `feat/metal`, 46 behind) |
| `ywageeh/maya-inkling-mini` | — | not a fork of tintero; that is MayaInk upstream |
| `SergioSV96/tintero` | `feat/full-7group-f16-lora` | PR #66, unmerged |
| `zhuchiheng/tintero` | `main` | this tree |

The zero counts are real, not a fetch artefact: the upstream merges pull requests as squash
commits, so the shas differ while the trees do not. `krescent`'s PR #62 and its cleanup branches are
all inside upstream already.

So the fork ecosystem holds exactly one thing that upstream does not: **PR #66, runtime LoRA over
seven weight groups** (`attn_q/k/v/gate/output` plus `ffn_gate_up_exps` and `ffn_down_exps`,
+1065/−122). Two points about it matter here:

- It has to be applied at runtime. Merging the rank-8 delta into the weights offline rounds it away
  at the IQ4_NL step size, so the adapter cannot be baked in.
- With no adapter loaded every call site returns before the first launch and the resident graph is
  untouched, so it costs nothing when unused.

Its own numbers — 98.6 tok/s at Batch=1, 199.9 aggregate at Batch=4 — come from a 24-layer
`inkling2_loop` build on IQ4_NL, so they say nothing about this 48-layer `inkling2` tree and are not
comparable to the tables above. Whether `ik2::layer_lora_pairs()` walks `n_layer` or `n_visit` decides
whether the 48-layer model can even enumerate its 336 LoRA tensors; that was not checked. Nothing
here needs LoRA unless the weights are fine-tuned, so the branch is left unmerged.

## Grouped expert verification on HIP: implemented, correct, and 2 % slower

Issue #37 says that with `IK2_BATCH>1` and a drafter the HIP build falls back to a per row ungrouped GEMV. The
cause is smaller than that: `batch_group_row` is only allocated inside `#ifndef STRATA_USE_HIP` in
`src/ik2/ik2_main.cu`, so on HIP `buf.row` is always null and the grouped branch of `ik2_decode.cu` is dead code
for every path, the single conversation window included. Removing those guards and widening the branch to
`S <= 64` speculative windows builds, passes `ik2_kernels_test` (726 ok, 0 FAIL) and is slower:

| depth | grouped verify | ungrouped | |
| ---: | ---: | ---: | ---: |
| 4,096 decode tok/s | 275.9 | 283.2 | -2.6 % |
| 32,768 decode tok/s | 264.6 | 270.4 | -2.1 % |
| 32,768 prefill tok/s | 2,971.5 | 2,977.5 | -0.2 %, noise |

The reason is arithmetic, not scheduling. `group_route` counts `groups = distinct + (S - distinct)/kGroupMax` with
`distinct = min(E, S)`, and this model has `E = 128`. A single conversation verifies `S = 8` rows, so
`groups = 8` and not one expert is merged: the only change left is the kernel swap (`rdna3_experts_block_gu/down`
instead of `experts_gate_up_swiglu/down`), and the block kernels pay a per group setup that eight rows cannot
amortise. Merging starts only once `S` passes the expert count, which a single sequence cannot reach; four
conversations would reach 32, and four conversations already win by dropping the drafter (149.5 against 105.8,
see the multi stream section). The three edits were reverted.

## The prefill attention tile width is monotone: wider wins, 8 waves is the peak

`rdna3_flash` (`src/ik2/ik2_attention_kernels.cu`) gives each CTA `waves * 16` queries and `IK2_FLASH_WAVES`
picks `waves`, so it is the same knob llama.cpp tunes with its adaptive query tile. On llama.cpp the wide tile has
to be switched by depth because it loses on a short ring; here there is nothing to switch, the curve is monotone
up to 8:

| `IK2_FLASH_WAVES` | 4,096 prefill (repeat 2) | 32,768 prefill (mean of 2) | 65,536 prefill (mean of 4) |
| ---: | ---: | ---: | ---: |
| 1 | 2,838.5 | 2,256.0 | - |
| 2 | 3,220.1 | 2,713.1 | - |
| 4, the old preset | 3,297.9 | 2,966.3 | 2,480.6 |
| **8, the preset now** | 3,292.6 | **3,005.6** | **2,539.1** |
| 16 | 3,245.6 | 2,928.0 | - |

Both repeats of 8 (3,008.5 and 3,002.7) sit above both repeats of 4 (2,975.9 and 2,956.6), so the +1.3 % at
32,768 is not noise; 4,096 is a tie. At 65,536 the gain grows to **+2.4 %** and the four samples separate
completely: 2,522.5 / 2,559.9 / 2,519.4 / 2,554.5 for 8 against 2,477.4 / 2,497.4 / 2,451.9 / 2,495.9 for 4.
16 is 2.9 % below 8 at 32,768 and needs a new `case` in the switch, which is not kept.

Making the width depend on the KV span, the way llama.cpp does, is a large loss here: a sliding layer's span is
its ring, 1,024 cells, so a narrow tile makes every CTA read that ring four times over.

| 32,768 prefill | wide everywhere | narrow below 4,096 | narrow below 16,384 |
| --- | ---: | ---: | ---: |
| `waves = 4` | 2,966.3 | 2,425.1 | 2,416.1 |
| `waves = 8` | 3,005.6 | 2,483.2 | 2,480.1 |

The two thresholds give the same answer because all 40 sliding layers fall below both. The adaptive branch was
removed. Decode does not use this kernel, so its column in these tables only shows the noise scale, about 2 %.

## What was not measured

- Quality: no KL or perplexity run against llama.cpp on this preset.
- Vision: the image encoder and `mmproj-F16.gguf` were not set up.
- Longer than 175k: the real long prompt table stops there. The engine accepts 262144.

