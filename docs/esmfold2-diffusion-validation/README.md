# Biohub ESMFold2 diffusion: fix and validation

[Code changes](https://github.com/saltzberg/ariax-formers/compare/afa2285260e36fd7f5c8d78972935b5bb9a01d7e...1f979f238d1f81b64591c9ee8ca551a996f555ec) · [Regression test](https://github.com/saltzberg/ariax-formers/blob/1f979f238d1f81b64591c9ee8ca551a996f555ec/tests/test_esmfold2_biohub_diffusion_cpu.py)

## What changed

In Biohub `esm` 3.4.1.post1, normalization is applied by a function. A separate layer was expected by the Ariax plugin. The transformer was rejected as `esmfold2:diff_transformer:spec_not_matched`, even with no padding.

The learned scale (`s_scale`), gate (`s_gate`) and shift (`s_shift`) are now mapped separately. The existing V2 projection is required to preserve both the scale and offset of the pair normalization. The original code is used for unsupported calls, including requests for intermediate states or strict FP32 computation with FP32 inputs.

## CPU regression test

From the [tested revision](https://github.com/saltzberg/ariax-formers/tree/1f979f238d1f81b64591c9ee8ca551a996f555ec) with the test dependencies installed:

```bash
PYTHONPATH=python python -m pytest -q tests/test_esmfold2_biohub_diffusion_cpu.py
```

All three new cases failed on v1.0.0 and passed with the patch. Layer outputs, projected biases, masking, multiple samples, cache invalidation and unsupported calls were checked. All 38 upstream contract tests passed on both revisions. In a separate, wider CPU check, the same three failures were seen on both revisions.

## GPU results

Biohub ESMFold2’s diffusion transformer was not recognized, so Ariax’s optimized code was skipped at every step. With this fix, it was used at all 200 steps in each test.

On an RTX 5070 Ti, predictions were 1.16× faster for single samples and 1.60× faster for a batch of five.

| Prediction after warmup | v1.0.0 | With fix | Speedup |
|---|---:|---:|---:|
| 308 positions | 17.78 s | 15.23 s | 1.18× |
| 323 positions | 19.40 s | 16.84 s | 1.15× |
| 308 positions + 12 padded (synthetic) | 19.24 s | 16.30 s | 1.18× |
| 308 positions, 5 samples | 30.96 s | 19.38 s | 1.60× |

The first two rows show medians over three seeds per input. The padding and five-sample tests used one seed each.

Peak process memory over the entire run, including diagnostics, was 15,162 MiB before and 15,402 MiB after the change. GPU activity was sampled about every half second. Peak temperature was 70°C. No thermal slowdown was reported.

## Method

- One RTX 5070 Ti, driver 580.178.04, CUDA 13.0, PyTorch 2.11.0. Ariax v1.0.0 `afa2285260e36fd7f5c8d78972935b5bb9a01d7e` was run first, then `1f979f238d1f81b64591c9ee8ca551a996f555ec` in a fresh process. The same CUDA binaries, prepared tensors, weights and case order were used.
- [Biohub ESMFold2 weights](https://huggingface.co/biohub/ESMFold2/tree/69869f737beffec5294845ede23db5fc0b4f509e), fused backend, 20 loops, no sequence alignment or templates. ESM-C weights were moved off the GPU between uses in both runs. Ariax `exact` mode was used throughout. The original transformer received FP32 inputs. The Ariax transformer uses BF16 internally and returns FP32.
- Two public Structure184 inputs: the same 293-residue PXR protein with `x00409-1` (15 ligand heavy atoms) or `x03004-1` (30). Seeds `17413`, `35317`, `89237` per ligand. Both extra cases used `x00409-1` and seed `17413`.
- The native noise schedule was capped at 256. A schedule length of 298 gave 200 diffusion steps, verified by counting transformer calls. Requesting 200 directly gave 134 steps in this release.
- One synchronized model call per case was timed after warmup, including weight transfers during the call and confidence prediction. Loading, input preparation, diagnostics, decoding and file writes were excluded. Speedups are medians of paired time ratios. The single-sample headline uses six unpadded pairs.
- All 601 recorded random tensors matched within each pair of separate diagnostic calls. The first transformer inputs still differed slightly between versions. Earlier model outputs also varied between calls at the same seed within each version. Final coordinate differences cannot be attributed solely to the patch.
- In both versions, one operation outside diffusion rejected FP32 input in the single-sample cases (`esmfold2:trunk:native_op_error`). Its fallback was unchanged.

## Transformer checks

In separate runs at seed `17413`, the original transformer was evaluated on the same input as the patched transformer at every step for both single inputs and the five-sample batch. The compiled GPU transformer ran 200 times per case. The V2 projection ran in each case. The first call was also checked with `AFM_DIFF_STRICT_FP32=1`: the original output was returned unchanged.

Over 1,400 sample-step comparisons, the median relative error was 0.661% and the maximum was 1.525%. Error is the length of the output difference divided by the length of the original output, treating each sample as one vector.

The padding case was synthetic. The native encoder drops trailing positions with no atoms. In both versions, 12 zero rows were restored after atom aggregation to test the full model with 320 positions. In a separate transformer check, changing only padded inputs left all 308 real outputs identical. With masking disabled, the outputs changed. In the batch check, perturbing one sample left the other four outputs identical.

## Coordinates and confidence

For the unpadded single predictions, the proteins were aligned on 1,172 backbone atoms (N, CA, C and O). Root-mean-square deviation (RMSD) was measured in ångströms (Å). Equivalent ligand atoms could be exchanged without fitting the ligand separately. Overall (pTM) and interface (ipTM) confidence are on a 0–1 scale. The summary shows median distances and median absolute score changes. Each per-seed score change is the patched score minus the original.

| Comparison | Pairs | Backbone RMSD | Ligand RMSD | pTM change | ipTM change |
|---|---:|---:|---:|---:|---:|
| Different versions, same seed | 6 | 0.042 Å | 0.106 Å | 0.00015 | 0.00037 |
| Same version and seed, first vs repeat | 12 | 0.025 Å | 0.026 Å | 0.00010 | 0.00081 |
| Same version, different seeds | 12 | 0.410 Å | 0.454 Å | 0.00398 | 0.02317 |

| Ligand | Seed | v1.0.0 (s) | With fix (s) | Backbone (Å) | Ligand (Å) | ipTM change |
|---|---:|---:|---:|---:|---:|---:|
| x00409-1 | 17413 | 17.64 | 15.67 | 0.044 | 0.047 | +0.00030 |
| x00409-1 | 35317 | 17.78 | 15.04 | 0.027 | 0.027 | +0.00002 |
| x00409-1 | 89237 | 18.06 | 15.23 | 0.024 | 0.037 | -0.00001 |
| x03004-1 | 17413 | 19.53 | 17.26 | 0.060 | 0.295 | -0.00321 |
| x03004-1 | 35317 | 19.40 | 16.66 | 0.142 | 0.164 | +0.00662 |
| x03004-1 | 89237 | 19.40 | 16.84 | 0.039 | 0.559 | -0.00044 |

All three seed pairs per ligand were used within each version. Median ligand RMSD between seeds was 0.454 Å before and 0.549 Å after the change. These comparisons share predictions.

In generation order, sample 1 ranked first by ipTM before the change and sample 2 afterward. Ligand RMSD between the highest-ranked predictions was 0.155 Å.

These comparisons measure changes in predictions for one protein and one GPU model. Accuracy against experimental structures was not assessed.
