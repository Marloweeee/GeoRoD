# Dataset converters

These scripts adapt the three original QRPO converters for local use. They retain
the Swift JSONL schema, prompts, split conventions and default ID offsets. The
changes add explicit input paths, validation and exclusive output creation. Run
from the repository root with the project dependencies installed. Supply your
own datasets. Existing output files are never overwritten.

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
  references). For the original `refs(unc).p`, append `--trust-pickle` **only
  if you trust its source**. Unpickling can execute arbitrary code. The converter
  uses the first sentence and the supplied split. The source boxes are pixel
  `xyxy` despite the COCO-style structure. Fractional pixels are truncated.
  IDs equal `100000 + ann_id`. When multiple references share an
  annotation, pass `--sample-id-source ref_id` with unique reference IDs.
  Missing annotation or image metadata is counted and skipped. Use `--also-all`
  to include `rs_all.jsonl`.
- **DIOR-RSVG** (source name `RSVG-DIOR`) requires `Annotations/*.xml` and
  `train.txt`, `val.txt`, `test.txt`. Split files index individual objects
  from zero in sorted XML filename order and then document order. Each index
  must appear exactly once across the splits. Each object requires a nonempty
  `<description>`. A missing expression stops conversion so a class label cannot
  silently replace a grounding query. IDs are `300000 + index`.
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
assistant message. The `images` field contains a local absolute path. Keep
these intermediate files local.

## Verify the splits

Count image–expression pairs, including each expression for a repeated image.
The following counts come from the manuscript, Section IV-A1. They are
reference values for a full local conversion.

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

A dash indicates a count unspecified in that section. Check source versions,
split files and skipped rows if the counts differ.

## Prepare a split for GeoRoD

Use a new output file in a parent directory of the images. Repeat for each
split using its corresponding image directory. See [data format](../../docs/data.md).

```sh
python -m georod.data from-swift --input data/rrsisd/swift/rs_train.jsonl \
  --image-root data/rrsisd/images --output data/rrsisd/train.jsonl
```

To test all three converters with temporary synthetic inputs, run
`python -B -m unittest discover -s tests -p test_converters.py -v`.
