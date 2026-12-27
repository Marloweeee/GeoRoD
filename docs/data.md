# Grounding data and evaluation

Run commands from the repository root. Python 3.9+ suffices for the JSONL tools and examples. The four queries in [examples](../examples/queries.jsonl) refer to a synthetic scene. The responses are scripted to exercise the metric definitions.

## Canonical split

Use one UTF-8 JSON object per image–expression pair. The required fields are shown below.

```json
{"id":"red","image":"images/scene.png","query":"the building with a red roof","bbox_2d":[90,100,330,350]}
```

- Give every expression a unique nonempty string `id`, including expressions sharing an image. Keep `query` free of image placeholders and prompt wrappers.
- Store images in or below the directory containing the split. Use relative paths with forward slashes. Absolute paths, parent traversal, missing files and links escaping the directory are rejected. `georod.data.load_records(path)` resolves the image paths at load time.
- Use integer `[x1,y1,x2,y2]` with `0 ≤ x1 < x2 ≤ 1000` and `0 ≤ y1 < y2 ≤ 1000`. Coordinates describe continuous box edges. Preserve the original pixels when available.

## Conversion

The following commands exercise all three conversions locally. Choose new output filenames for each run. The output directory must contain the images, either directly or in subdirectories.

```bash
python -m georod data normalize --input examples/pixels.jsonl --output examples/normalized.jsonl
python -m georod data to-swift --input examples/normalized.jsonl --output examples/train.swift.jsonl
python -m georod data from-swift --input examples/train.swift.jsonl --output examples/restored.jsonl
```

**Pixels.** Supply `bbox_xyxy` in original pixels and `image_size` as `[width,height]` in place of `bbox_2d`. The normalizer computes `floor(1000 × x / width)` and `floor(1000 × y / height)`. It retains both pixel fields and rejects out-of-bounds inputs and boxes that collapse after quantization.

**Swift export.** The exported record contains `sample_id`, a one-element `images` list with a `path`, a user message with one `<image>` marker and an assistant message with normalized JSON. The pixel box goes in `solution.arguments.coordinate`, and `additional_paras.image_size` gives the dimensions. Paths are relative to the export directory. Launch readers that use working-directory-relative paths from the export directory. Without original pixels, export rescales normalized edges to possibly fractional pixels. Quantization loses precision. For this reason, use the original pixel fields whenever available. If `image_size` is absent, export reads the PNG or JPEG header.

**Swift import.** The importer also accepts a single image path string, an integer `sample_id` and a JSON string for `additional_paras`. IDs become strings. It extracts the expression from `Locate {expression}, output its bbox coordinates using JSON format.` and derives the target from the pixel box and dimensions, independently of the assistant response. Other dataset-specific metadata stays in the original Swift files. For absolute image paths, pass `--image-root` explicitly. Paths under this root retain their subdirectories. Other paths are relocated by filename directly under the root. Distinct source paths mapping to one file cause an error.

## Benchmark preparation

Obtain each benchmark separately under its own terms and preserve its published splits. The following layout uses a local `images/` directory in each dataset. Set `--image-prefix` and `--image-root` to the same directory if your layout differs. The intermediate Swift files contain local absolute paths.

| Dataset | Inputs relative to the dataset directory | Conversion rule |
| --- | --- | --- |
| RRSIS-D | `instances.json`, `refs.json`, `images/` | Join references to annotation and image IDs. Use the first sentence, the supplied split and pixel xyxy boxes. With shared annotation IDs use `--sample-id-source ref_id`. The optional `--trust-pickle` reads `refs(unc).p` instead of JSON. Use only trusted pickles because loading them can execute code. |
| DIOR-RSVG | `Annotations/*.xml`, `train.txt`, `val.txt`, `test.txt`, `images/` | Read each object's description and bounding box. Split IDs index objects starting at zero in sorted XML filename order and then document order. |
| AVVG-refGeo | `metainfo/avvg_train.jsonl`, `metainfo/avvg_test.jsonl`, `images/` | Use each question and its pixel xyxy box. The source converter needs Pillow to read image dimensions. Check `convert_stats.json` for clipped or omitted rows. |

```bash
python tools/data/convert_rrsisd_to_jsonl.py --src-dir data/rrsisd --image-prefix data/rrsisd/images --out-dir data/rrsisd/swift
python tools/data/convert_rsvg_dior_to_jsonl.py --src-dir data/dior --image-prefix data/dior/images --out-dir data/dior/swift
python tools/data/convert_avvg_refgeo_to_jsonl.py --src-dir data/avvg --image-prefix data/avvg/images --out-dir data/avvg/swift

for split in train test; do
  python -m georod data from-swift --input "data/rrsisd/swift/rs_${split}.jsonl" --image-root data/rrsisd/images --output "data/rrsisd/${split}.jsonl"
  python -m georod data from-swift --input "data/dior/swift/rsvg_${split}.jsonl" --image-root data/dior/images --output "data/dior/${split}.jsonl"
  python -m georod data from-swift --input "data/avvg/swift/avvg_${split}.jsonl" --image-root data/avvg/images --output "data/avvg/${split}.jsonl"
done
```

For validation, repeat the RRSIS-D and DIOR-RSVG import commands with `split=val`. [Check split counts](../tools/data/README.md#verify-the-splits) and any skipped annotations against the original release before training or reporting results. Keep the combined split out of training.

Check the canonical splits with the [V1.7 protocol](protocol.md) before running the models.

```bash
python -m georod check --benchmark rrsisd --split train --data data/rrsisd/train.jsonl
python -m georod check --benchmark rrsisd --split test --data data/rrsisd/test.jsonl
python -m georod check --benchmark dior --split test --data data/dior/test.jsonl
python -m georod check --benchmark avvg --split test --data data/avvg/test.jsonl
```

## Evaluation

```bash
python -m georod eval --benchmark custom --data examples/queries.jsonl --predictions examples/predictions.jsonl
python -m georod eval --benchmark custom --data examples/queries.jsonl --predictions examples/predictions.jsonl --baseline examples/baseline.jsonl
```

Supply one prediction per query, keyed by the same string ID. Order is immaterial. Missing, unknown or duplicate IDs fail validation. Keep raw responses as strings, including empty or malformed outputs.

```json
{"id":"red","greedy":"{\"bbox_2d\":[110,100,330,350]}"}
```

- Each unparseable response scores zero IoU. `mIoU` averages greedy IoU over all queries. `Pr@τ` counts **IoU strictly greater than τ** for each threshold from 0.5 through 0.9 in steps of 0.1. These scores are percentages.
- For greedy evaluation, omit `samples`. For the paper's diagnostic, draw eight independent samples per query from the same model, excluding the greedy pass. The CLI requires eight samples for each query when a sample list is provided. Identical text from independent draws is allowed.
- `best_of_G_mIoU` averages the maximum sampled IoU per query. `Pass@G` is the percentage of queries with any sampled IoU above 0.5. The ground truth selects the best sample only for this diagnostic. `gap_iou_pp` averages best sampled IoU minus greedy IoU in percentage points. `gap_acc_pp` subtracts greedy Pr@0.5 from Pass@G. Both gaps can be negative.
- For Table VIII use the same SFT prediction file with independent samples as `--baseline` for every post-trained model. The baseline greedy outcome determines recovery (miss) or retention (hit). The baseline sampled outcome splits each into two groups. Each group's numerator counts the candidate model's **greedy** hits. Empty groups return a null rate. Overall accuracy divides total hits by total queries.

The fixture has one query in each group. Two greedy hits and three sampled hits give 50% Pr@0.5, 75% Pass@8 and a 25-point accuracy gap. Greedy mIoU is approximately 47.92% and best-of-eight mIoU is 75%. Relative to the baseline, one query is recovered and one is lost. These values check the implementation on the toy scene only.

## Integrity checks

The raw converters reject an identical example across splits using the resolved image path, whitespace-normalized case-insensitive query and clipped pixel box. A shared image with a different query is allowed. The optional combined export is excluded from this check. Renamed copies of an image require separate checks. On loading a normalized or Swift split, declared PNG and JPEG dimensions are checked against the file header. Model input also checks the decoded image size when dimensions are supplied.
