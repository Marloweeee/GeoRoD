# Dataset converters

Convert the original annotations to Swift JSONL from the repository root.
Use a new output directory for each conversion.

## Convert annotations

```sh
python tools/data/convert_rrsisd_to_jsonl.py \
  --src-dir data/rrsisd --image-prefix data/rrsisd/images \
  --out-dir data/rrsisd/swift --also-all

python tools/data/convert_rsvg_dior_to_jsonl.py \
  --src-dir data/dior --image-prefix data/dior/images \
  --out-dir data/dior/swift

python tools/data/convert_avvg_refgeo_to_jsonl.py \
  --src-dir data/avvg --image-prefix data/avvg/images \
  --out-dir data/avvg/swift
```

- **RRSIS-D** requires `instances.json` and `refs.json` (a JSON array of
  references). For a trusted `refs(unc).p` file, append `--trust-pickle`.
  Pickle files can execute code when loaded. The converter
  uses the first sentence and the supplied split. The source boxes are pixel
  `xyxy` despite the COCO-style structure. Fractional pixels are truncated.
  IDs equal `100000 + ann_id`. When multiple references share an
  annotation, pass `--sample-id-source ref_id` with unique reference IDs.
  Missing annotation or image metadata is counted and skipped. Use `--also-all`
  to include `rs_all.jsonl`.
- **DIOR-RSVG** (source name `RSVG-DIOR`) requires `Annotations/*.xml` and
  `train.txt`, `val.txt`, `test.txt`. Split files index individual objects
  from zero in sorted XML filename order and then document order. Each index
  must appear exactly once across the splits. Use each object's `<description>`
  as the referring expression. IDs are `300000 + index`.
- **AVVG-refGeo** requires `metainfo/avvg_train.jsonl` and
  `metainfo/avvg_test.jsonl`. Pillow reads image dimensions. Valid rows receive
  consecutive IDs starting at 400000 across train then test. Inspect
  `convert_stats.json` for clipped rows and skips due to missing images, bad
  boxes or empty questions. Original boxes and polygons remain in the metadata.

DIOR-RSVG and AVVG-refGeo round coordinates to the nearest pixel before
clipping. Each converter requires image filenames relative to `--image-prefix`.
A box with no visible area after clipping is rejected. Conversion stops if a
positive-area box collapses after normalization. The Swift record stores
pixel `xyxy` in `solution.arguments.coordinate` and a 0–1000 `bbox_2d` in the
assistant message. The `images` field stores the absolute image path.

## Verify the splits

Section IV-A1 counts each image–expression pair as one query.

```sh
wc -l data/rrsisd/swift/rs_train.jsonl data/rrsisd/swift/rs_val.jsonl \
      data/rrsisd/swift/rs_test.jsonl data/dior/swift/rsvg_test.jsonl \
      data/avvg/swift/avvg_test.jsonl
```

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| RRSIS-D | 12,181 | 1,740 | 3,481 |
| DIOR-RSVG | — | — | 7,500 |
| AVVG-refGeo | — | — | 6,139 |

A dash indicates an unreported split size.

## Prepare a split for GeoRoD

Use a new output file in a parent directory of the images. Repeat for each
split using its corresponding image directory. See [data format](../../docs/data.md).

```sh
python -m georod.data from-swift --input data/rrsisd/swift/rs_train.jsonl \
  --image-root data/rrsisd/images --output data/rrsisd/train.jsonl
```
