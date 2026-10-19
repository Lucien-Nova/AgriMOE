# Agriculture-Vision 2021 Data Card

## Local status

- Archive: `datasets/Agriculture-Vision/Agriculture-Vision-2021.tar.gz`
- Extracted root: `datasets/Agriculture-Vision/Agriculture-Vision-2021/`
- Archive integrity: `gzip -t` passed on 2026-07-24
- Extracted size: approximately 24 GB
- Audit status: all expected components are aligned by sample ID

## Splits

| Split | Samples | RGB | NIR | Valid mask | Boundary | Nine labels |
|---|---:|---:|---:|---:|---:|---:|
| train | 56,944 | yes | yes | yes | yes | yes |
| val | 18,334 | yes | yes | yes | yes | yes |
| test | 19,708 | yes | yes | yes | yes | hidden |

Every RGB, NIR, mask, boundary and available class-label component has an exactly matching
sample ID. Sixty-four samples per split were decoded during the audit and all inspected arrays
were spatially aligned at 512×512.

## Labels

The official pixel-level classes are:

1. double plant
2. drydown
3. endrow
4. nutrient deficiency
5. planter skip
6. storm damage
7. water
8. waterway
9. weed cluster

## AgriMoE representation

- RGB is exposed as `UnifiedAgriSample.rgb` with shape `[3, 512, 512]`.
- NIR is exposed as a one-band `UnifiedAgriSample.msi` tensor with shape `[1, 512, 512]`.
- RGB and NIR share one `pair_id` because they are pixel aligned.
- The NIR wavelength defaults to a configurable 800 nm approximation. Agriculture-Vision does
  not provide one precise center wavelength in this archive, so this value must not be reported
  as official sensor metadata.
- Train/validation targets contain `[9, 512, 512]` boolean labels, a valid-pixel mask and a
  boundary mask. Test labels remain unavailable and are never synthesized.

## Generated artifacts

- `manifests/train.txt`
- `manifests/val.txt`
- `manifests/test.txt`
- `manifests/audit.json`
- `manifests/audit_run.log`

The manifests make dataset ordering deterministic and avoid scanning hundreds of thousands of
files at every training startup.
