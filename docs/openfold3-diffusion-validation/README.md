# OpenFold3 diffusion: patch and validation

[Code changes](https://github.com/saltzberg/ariax-formers/compare/afa2285260e36fd7f5c8d78972935b5bb9a01d7e...1e339008cf5d95d77b5be85b71eabc63ccd62d99) · [Regression tests](https://github.com/saltzberg/ariax-formers/blob/1e339008cf5d95d77b5be85b71eabc63ccd62d99/tests/test_openfold3_diffusion_cpu.py)

With DeepSpeed attention off, Ariax’s optimized transformer was used at all 200 diffusion steps after the patch. All seven predictions were faster, but ligand positions varied more between runs at the same seed. The default DeepSpeed path was retained and was faster in the five-sample test.

## What changed

OpenFold3’s 24-block diffusion transformer was not recognized by the shared Ariax adapter. The original transformer was used even when DeepSpeed attention was off. The `_mask_trans` argument was also rejected when the call was checked separately.

The patch maps OpenFold3’s normalization and output gates to the existing Ariax implementation. Within each adaptive normalization layer, `linear_g` supplies the scale and `linear_s` the shift. The attention and transition output gates are `linear_ada_out` and `linear_g`, respectively. The query and sample dimensions are handled separately so that five samples for one input can share the same pair features.

The original OpenFold3 implementation is retained when another attention backend is requested or when padding must be masked in the transition layer.

## CPU regression tests

From the [tested revision](https://github.com/saltzberg/ariax-formers/tree/1e339008cf5d95d77b5be85b71eabc63ccd62d99) with the test dependencies installed:

```bash
PYTHONPATH=python python -m pytest -q tests/test_openfold3_diffusion_cpu.py
```

All four cases failed on Ariax v1.0.0 and passed with the patch. The fourth requires OpenFold3. In a separate FP32 check of all 24 installed blocks, the maximum absolute output difference was 1.19 × 10⁻⁶.

All 38 upstream API compatibility tests passed locally on both versions. In a wider CPU check, 56 tests passed with the patch. The same three tests failed on both versions:

- `test_boltzgen_auto_hook_and_miniformer_fp32_s_cast`
- `test_w12_diffusion_graph_runner_nested_mutation_and_rollout`
- `test_is_native_pf_bwd_supported_dtri64_and_direct_fwd_guards`

## GPU results

| Prediction after warmup | DeepSpeed attention | Pairs | Ariax v1.0.0 | With patch | Speedup |
|---|---|---:|---:|---:|---:|
| 308 positions | Off | 3 | 12.37 s | 11.78 s | 1.04× |
| 323 positions | Off | 3 | 14.15 s | 13.26 s | 1.07× |
| 308 positions, 5 samples | Off | 1 | 17.78 s | 15.05 s | 1.18× |
| 308 positions, 5 samples | On (default) | 1 | 14.63 s | 14.78 s | Original code in both versions |

One synchronized model call was timed per case and version after warmup. Confidence prediction was included. Loading, input preparation, diagnostic tracing, final score calculation and file writes were excluded. The release was tested first for each sample count.

Times and paired speedups are medians across seeds. Speedup was calculated before rounding by dividing each release time by its matched patched time. Across all six single predictions with DeepSpeed off, the median times were 13.22 s and 12.52 s. The median paired speedup was 1.05×. Peak GPU memory allocated by PyTorch during the timed calls rose from 2.533 GiB to 2.933 GiB.

## Test settings

- One RTX 5070 Ti, PyTorch 2.10.0, CUDA 13.0, OpenFold3 `0.4.1.dev0`, original `p2-155k` EMA checkpoint.
- Ariax [v1.0.0](https://github.com/cytokineking/ariax-formers/commit/afa2285260e36fd7f5c8d78972935b5bb9a01d7e) and [patch](https://github.com/saltzberg/ariax-formers/commit/1e339008cf5d95d77b5be85b71eabc63ccd62d99), both activated with `targets=['openfold3'], backend='cuda', precision='exact'`. The optimized denoiser uses BF16 internally with FP32 inputs and outputs.
- `AFM_OPENFOLD3_VERSION=0.4.1` was set on both versions. Without this hint, a separate CUDA error occurred in the release’s automatic PairFormer version check before diffusion. Those attempts were excluded.
- One 293-residue PXR protein with two public Structure184 ligands: `x00409-1` (15 atoms) and `x03004-1` (30 atoms). Both were tested at seeds `17413`, `35317` and `89237`. The five-sample batch used `x00409-1` and seed `17413` in one call.
- All 467 supplied alignment rows plus the query were retained. One missing trailing gap was added to the final row in the OpenFold3 parser copy. The same prepared tensors were used for both versions. No templates were supplied.

The following settings were used in the OpenFold3 runner configuration. Only `use_deepspeed_evo_attention` was changed from the default attention comparison. The native `_mask_trans=True` setting was retained.

```yaml
model_update:
  presets: [predict, low_mem]
  custom:
    architecture:
      shared:
        num_recycles: 3
        diffusion:
          no_full_rollout_steps: 200
    settings:
      memory:
        eval:
          use_deepspeed_evo_attention: false
dataset_config_kwargs:
  msa:
    moltypes: [protein]
    subsample_main: false
```

## Execution and padding checks

With DeepSpeed off, each case was run three times per version: first call, diagnostic trace and timed repeat. All 66 structures and their scores and tensors were read back with the OpenFold3 reader. The `openfold3:diff_transformer_fwd:cuda` count rose from zero to 200 per call, or 4,200 across 21 patched calls. The original transformer was entered 1,400 times across the seven release traces and never in the patched traces. Cross-attention and PairFormer routing were unchanged.

With DeepSpeed on, the original transformer was used for all 200 steps in each five-sample call. All 15 outputs from the three patched calls passed readback.

OpenFold3 has no input setting for a target padded length. Padding was therefore tested on the transformer alone using real inputs from the first diffusion step. With 12 masked positions added, all three patched calls used the original implementation (`masked_transition_unsupported`). Outputs at the 308 real positions were identical across versions and were unaffected by changes to the padded values. This test is excluded from prediction timings.

## Coordinates and confidence

Proteins were aligned on 1,172 backbone atoms (N, CA, C and O). Root-mean-square deviation (RMSD) was measured in ångströms (Å). Equivalent ligand atoms could be exchanged without fitting the ligand separately. The table shows matched single predictions with DeepSpeed off. The change in protein–ligand interface confidence (chain-pair ipTM) is the patched value minus the release value.

| Ligand | Seed | v1.0.0 (s) | With patch (s) | Backbone RMSD (Å) | Ligand RMSD (Å) | ipTM change |
|---|---:|---:|---:|---:|---:|---:|
| x00409-1 | 17413 | 12.39 | 11.87 | 0.043 | 0.286 | +0.00085 |
| x00409-1 | 35317 | 12.11 | 11.67 | 0.043 | 0.039 | +0.00063 |
| x00409-1 | 89237 | 12.37 | 11.78 | 0.056 | 0.283 | −0.00067 |
| x03004-1 | 17413 | 14.04 | 13.30 | 0.043 | 0.138 | −0.00893 |
| x03004-1 | 35317 | 14.17 | 13.18 | 0.053 | 1.374 | −0.06737 |
| x03004-1 | 89237 | 14.15 | 13.26 | 0.135 | 0.360 | −0.00366 |

Across these six pairs, median backbone RMSD was 0.048 Å and median ligand RMSD was 0.285 Å. The median absolute change in ranking score was 0.00185 and in chain-pair ipTM was 0.00225.

| Single predictions compared within each version | Pairs per version | Median ligand RMSD, v1.0.0 | Median ligand RMSD, patch |
|---|---:|---:|---:|
| Same seed, first call vs timed repeat | 6 | 0.010 Å | 0.122 Å |
| Same seed, diagnostic call vs timed repeat | 6 | 0.012 Å | 0.205 Å |
| Different seeds, all three pairs per ligand | 6 | 0.692 Å | 1.191 Å |

The largest same-seed ligand RMSD was 1.351 Å with the patch and 0.033 Å on v1.0.0. For `x03004-1` at seed `35317`, the timed predictions differed by 1.374 Å between versions. The ranking score changed from 0.886985 to 0.831431 and chain-pair ipTM from 0.841525 to 0.774156.

In the five-sample batch, sample 3 ranked first on the release and sample 2 with the patch. Ligand RMSD between these two predictions was 0.433 Å. The release’s own first and diagnostic calls ranked sample 5 first. The order by chain-pair ipTM was unchanged between timed calls.

## Numerical checks

The trunk outputs (`si_trunk`, `zij_trunk`) and raw distance scores (`distogram_logits`) matched bit for bit across all seven timed pairs. All 605 recorded random draws per diagnostic trace matched. Small differences were already present at the input to the first diffusion transformer call (maximum relative difference 5.30 × 10⁻⁸).

For a direct comparison, the original and optimized transformers were given identical inputs captured at steps 1, 100 and 200 from both versions. Across 42 comparisons, the median relative output difference was 1.687% and the maximum was 2.678%. Each difference was calculated as the length of the output difference vector divided by the length of the original output vector. Duplicate calls on each fixed input gave bitwise-identical results within each implementation.

The cause of the increased variation in full predictions remains unresolved. These tests measure repeatability, not accuracy against experimental structures.
