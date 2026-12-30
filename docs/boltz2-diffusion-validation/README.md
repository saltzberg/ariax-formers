# Boltz-2 diffusion acceleration: fix and validation

[Code changes](https://github.com/saltzberg/ariax-formers/compare/afa2285260e36fd7f5c8d78972935b5bb9a01d7e...8e9586c151d3255d32707b8cbb7e39fa14f619cf) · [Regression test](https://github.com/saltzberg/ariax-formers/blob/8e9586c151d3255d32707b8cbb7e39fa14f619cf/tests/test_w165_boltz2_diff_hoist_cpu.py#L1401)

## What changed

The optimized diffusion transformer was used during warmup, but the slower PyTorch version was recorded for reuse at each diffusion step. The prediction completed without an error, even when the input had no padding.

A mask identifies which input positions are padding. Masks created under `torch.inference_mode()` lack the version counter used by Ariax’s usual check. Without a saved result, the optimized transformer was bypassed during CUDA graph capture. The diagnostic was `boltz2:diff_transformer_fwd:unclassified_mask_during_capture`.

With the fix, an inference-mode mask is read directly if the usual check returns no result during graph warmup or refresh. No extra scan is performed during capture or ordinary inference. PyTorch is still used when the mask cannot be verified.

## CPU regression test

From the [tested checkout](https://github.com/saltzberg/ariax-formers/tree/8e9586c151d3255d32707b8cbb7e39fa14f619cf) with PyTorch and the repository’s test dependencies installed:

```bash
PYTHONPATH=python python -m pytest -q tests/test_w165_boltz2_diff_hoist_cpu.py
```

The existing test was extended to cover both ordinary and inference-mode masks. On v1.0.0 with the extended test, the ordinary mask passed and the inference-mode mask failed. With the fix, all 25 tests in the file passed (Python 3.12, PyTorch 2.12.0, pytest 9.0.3).

Across five related test files, 58 tests passed before the fix and 59 afterward. The same test failed on both versions: `test_w12_diffusion_graph_runner_nested_mutation_and_rollout` at `tests/test_w12_plugins_diffusion_cpu.py:198`.

## GPU validation

The slower PyTorch transformer was recorded during CUDA graph capture in all 8 tests with v1.0.0 and none with the fix. Speedup: 1.98× for single predictions (median of 6 pairs), 3.03× for one 5-sample call.

Median ligand displacement was 1.24 Å between versions and 1.15 Å between seeds. Coordinates varied even at a fixed seed within each version.

## Method

- Pairs: same RTX 5070 Ti, weights, input tensors and seed. Each version was run in a fresh process. Run order was alternated and inputs checked for changes.
- Settings: Ariax `exact` mode, BF16 mixed precision, 3 recycles, 200 diffusion steps, physical and contact guidance, 3 particles per sample. Samples were generated in parallel and scored sequentially.
- Seeds: `17413`, `35317`, `89237` per ligand, reset before each call. Two extra tests used `x00409-1` and seed `17413`: 12 padded positions or 5 samples.
- Timing: each model call was timed after warmup until the GPU finished. Confidence prediction was included. Loading, input preparation, tracing, final score aggregation and file writes were excluded. Switches to PyTorch were counted once when GPU operations were recorded.
- Coordinates: proteins were aligned on 1,172 backbone atoms (N, CA, C and O across 293 residues). Root-mean-square deviation (RMSD) measures distances between corresponding atoms in ångströms (Å). Equivalent ligand atoms could be exchanged without fitting the ligand separately.

## Inputs and versions

- Public Structure184 inputs: PXR with ligand `x00409-1` (15 heavy atoms) or `x03004-1` (30). Both ligands were verified against the chemical records. Shared 456-row sequence alignment, no templates.
- Ariax v1.0.0 `afa2285260e36fd7f5c8d78972935b5bb9a01d7e` and patch `8e9586c151d3255d32707b8cbb7e39fa14f619cf`.
- Boltz 2.2.1, PyTorch 2.7.1, CUDA 12.8, driver 580.178.04. One host. GPU 0: smaller input and 5-sample test. GPU 1: larger input and padding test.

## Results

Batch metadata transfer failed twice before prediction. With Boltz’s transfer method, all 16 planned processes returned finite outputs of the expected shape. No earlier timings were reused.

### Time and memory

Times are medians. Speedup is the median of paired time ratios. Peak GPU memory is the highest process reading, sampled about every 50 ms including diagnostics.

| Input and samples per call | Pairs | v1.0.0 | With fix | Speedup | Peak GPU memory, MiB, before → after |
|---|---:|---:|---:|---:|---:|
| x00409-1, 308 positions, 1 sample | 3 | 18.42 s | 9.34 s | 1.98× | 6,012 → 5,990 |
| x03004-1, 323 positions, 1 sample | 3 | 19.07 s | 9.53 s | 2.00× | 6,144 → 6,120 |
| x00409-1, 308 real + 12 empty, 1 sample | 1 | 20.42 s | 11.37 s | 1.80× | 6,048 → 6,024 |
| x00409-1, 308 positions, 5 samples | 1 | 56.72 s | 18.70 s | 3.03× | 6,842 → 6,662 |

First call, 6 pairs: median 19.35 s before, 10.11 s after. Peak PyTorch allocations matched on repeat calls. Peak temperature: 71°C. Power limits but no thermal throttling were reported.

### Coordinates and confidence

Medians are shown. Confidence differences are absolute on a 0 to 1 scale. Ligand ipTM measures confidence in the protein–ligand interface.

| Comparison | Pairs | Backbone RMSD | Ligand RMSD | Overall confidence | Ligand ipTM |
|---|---:|---:|---:|---:|---:|
| Different versions, same seed, warm calls | 6 | 0.40 Å | 1.24 Å | 0.0026 | 0.0047 |
| Same version and seed, first versus warm call | 12 | 0.32 Å | 0.62 Å | 0.0010 | 0.0052 |
| Same version, different seeds, warm calls | 12 | 0.34 Å | 1.15 Å | 0.0022 | 0.0063 |

All 3 seed pairs per ligand and version were compared, so predictions were shared across pairs. Median ligand RMSD between seeds: 1.51 Å before, 0.82 Å after.

| Ligand | Seed | v1.0.0 (s) | With fix (s) | Backbone (Å) | Ligand (Å) | Confidence change, fix minus v1.0.0 |
|---|---:|---:|---:|---:|---:|---:|
| x00409-1 | 17413 | 18.42 | 9.30 | 0.31 | 1.05 | +0.00310 |
| x00409-1 | 35317 | 18.50 | 9.34 | 0.44 | 1.43 | -0.00231 |
| x00409-1 | 89237 | 18.39 | 9.39 | 0.25 | 0.75 | +0.00022 |
| x03004-1 | 17413 | 19.07 | 9.53 | 1.02 | 0.41 | -0.00544 |
| x03004-1 | 35317 | 19.18 | 9.56 | 0.46 | 1.61 | -0.00216 |
| x03004-1 | 89237 | 18.92 | 9.52 | 0.36 | 1.52 | +0.00283 |

### Padding and multiple samples

The padded mask was recognized. In a separate check, changing the 12 padded values left all 308 real transformer outputs bit-identical. With masking disabled, the same change affected real outputs.

Samples were numbered 1 to 5 in generation order. Both confidence and ligand ipTM ranked sample 2 first before the fix (confidence 0.95435) and sample 5 afterward (0.95446). Ligand RMSD between these poses was 0.36 Å after symmetry correction and 1.34 Å in fixed atom order.

## Interpretation

Separate diagnostic calls were made outside the timed comparisons. All 1,001 noise and coordinate transformation tensors matched within each diagnostic pair, as did the outputs before diffusion. During diffusion, structures were selected for further refinement by intermediate score. Selections differed in 26 to 34 of 53 rounds across the 6 pairs.

Only one protein and one GPU model were tested. Accuracy was not assessed against experimental structures.
