# GeoRoD V1.7 data and evaluation protocol

## Check a split before training or evaluation

From the repository root, pass the canonical annotated JSONL file for the original split.

```bash
python -m georod.protocol --benchmark rrsisd --split test --data data/rrsisd/test.jsonl
```

Each row represents one image–expression pair. Several queries may share an image. The [reader](../georod/dataset/grounding.py) checks IDs, local image paths and boxes. The [split guard](../georod/protocol.py) checks the full row count before any shuffling, batching or subsampling. A count match alone cannot establish split identity. Verify the release and query IDs against the source annotations.

| Benchmark | CLI key | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| RRSIS-D | `rrsisd` | 12,181 | 1,740 | 3,481 |
| DIOR-RSVG | `dior` | — | — | 7,500 |
| AVVG-refGeo | `avvg` | — | — | 6,139 |

The counts come from Section IV-A. Use `train`, `val` or `test` for the split. A dash means V1.7 gives no count. The command reports `count_checked: false` for those splits and for `custom` data. A known count mismatch stops execution. In particular, a 7,422-query DIOR test split cannot be used for the 7,500-query comparison.

## Training and scoring

- **Targets.** Use horizontal boxes in top-left and bottom-right order, normalized to [0, 1000]. For RRSIS-D use the box enclosing the annotated target region.
- **RRSIS-D training.** V1.7 starts from Qwen3-VL-4B-Instruct. One SFT epoch at 1e-5 initializes the student, privileged teacher and fixed reference. Post-training runs for one epoch, 870 updates at 1e-6, with per-device batch size 4 and two gradient accumulation steps. Sample eight responses per query with temperature 0.7, top-p 0.95 and a 64-token limit.
- **Routing.** A valid response earns `0.6 IoU + 0.3 GIoU + 0.1 × 1[IoU ≥ 0.5]`. Invalid responses earn −0.2. Compute advantages over the complete group. Invalid boxes, IoU below 0.3 or advantage below −0.5 imply failure. Of the remaining responses, IoU at least 0.5 and nonnegative advantage define good rollouts. The rest are ambiguous. GRPO covers good and ambiguous rollouts. Only failures receive VPD.
- **Greedy evaluation.** Produce one student prediction per query. Invalid outputs contribute zero IoU. Report arithmetic mean IoU and the percentage of predictions with IoU **strictly greater** than each threshold. An IoU of exactly 0.5 earns the training hit bonus but misses Pr@0.5.
- **Gap diagnostic.** For the same checkpoint draw eight additional samples per query, excluding the greedy prediction. The per-query IoU gap equals the largest sampled IoU minus greedy IoU. Threshold both independently at 0.5. Pass@8 minus greedy Pr@0.5 gives the accuracy gap in percentage points. Use ground truth to select a sample only in this offline diagnostic.

## Manuscript reference values

These percentages are transcribed from V1.7 Tables II and III for comparison. They are independent of the evaluation code. A local run must compute its scores from its own predictions.

| RRSIS-D test | Pr@0.5 | Pr@0.6 | Pr@0.7 | Pr@0.8 | Pr@0.9 | mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL-4B after SFT | 76.96 | 71.56 | 64.00 | 52.60 | 34.24 | 68.09 |
| GeoRoD-4B | 79.23 | 73.92 | 66.65 | 55.30 | 36.28 | 70.12 |

| Test split | Model | Pr@0.5 | Pr@0.7 | mIoU |
| --- | --- | ---: | ---: | ---: |
| DIOR-RSVG | Qwen3-VL-4B after SFT | 77.12 | 66.01 | 68.41 |
| DIOR-RSVG | GeoRoD-4B | 79.08 | 68.17 | 69.93 |
| AVVG-refGeo | Qwen3-VL-4B after SFT | 36.28 | 34.42 | 33.43 |
| AVVG-refGeo | GeoRoD-4B | 41.39 | 39.37 | 37.86 |
