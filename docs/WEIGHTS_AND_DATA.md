# Weights, Datasets, and Benchmark Splits

AutoLabel-Pro keeps all model weights and datasets **outside git**. The
repository only contains source code, configs, docs, tiny synthetic sample
images, and unit tests. This document explains where each external artifact
goes, how to fetch it, and which license applies.

## 1. Model weights

Default configs (`configs/default_pipeline.yaml`, `configs/cricket_test.yaml`,
`configs/sample_demo.yaml`) reference weights by filename relative to the
repository root:

| File | Approx. size | Used by | Default config key |
| --- | ---: | --- | --- |
| `yoloe-26l-seg.pt` | ~76 MB | YOLOE open-vocabulary detector (`ultralytics.YOLOE`) | `models.yoloe.weights` |
| `mobileclip2_b.ts` | ~242 MB | MobileCLIP2-B TorchScript text encoder loaded by Ultralytics for YOLOE prompts | auto-resolved by Ultralytics |
| `sam3.pt` | ~3.2 GB | SAM 3 mask/box verifier (`ultralytics.SAM`) | `models.sam3_verifier.weights` |
| `yolo11m.pt` | ~40 MB | Optional self-training base model (`autolabel selftrain`) | `selftrain.model` |

Hugging Face-hosted models used by `transformers` (cached under
`~/.cache/huggingface` or `HF_HOME`, **not** in this repo):

- `IDEA-Research/grounding-dino-base` (Grounding DINO)
- `google/owlv2-base-patch16-ensemble` (OWLv2)

### Automated fetch

```powershell
# All weights (sam3.pt requires HF_TOKEN + accepted license, see below)
python scripts/fetch_weights.py

# Individual weights
python scripts/fetch_weights.py --only yoloe mobileclip
python scripts/fetch_weights.py --only sam3 --out-dir .
```

### Manual fetch

#### `yoloe-26l-seg.pt`

```powershell
curl.exe -L -o yoloe-26l-seg.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg.pt
```

#### `mobileclip2_b.ts`

Ultralytics normally downloads this automatically into the working directory
the first time YOLOE text prompts are encoded. To pre-fetch it:

```powershell
curl.exe -L -o mobileclip2_b.ts https://github.com/ultralytics/assets/releases/latest/download/mobileclip2_b.ts
```

Upstream source: Apple MobileCLIP2-B (<https://huggingface.co/apple/MobileCLIP2-B>).

#### `sam3.pt` (gated)

1. Request access at <https://huggingface.co/facebook/sam3> and accept the SAM License.
2. Authenticate (`huggingface-cli login` or set `HF_TOKEN`).
3. Download:

```powershell
hf download facebook/sam3 sam3.pt --local-dir .
# or
python scripts/fetch_weights.py --only sam3
```

If you do not have gated access, you can run with SAM 3 disabled:

```powershell
autolabel run --config configs/sample_demo.yaml --skip-sam
# or set models.sam3_verifier.enabled: false in your config
```

### Weight checksums / sizes

The original local audit recorded:

- `sam3.pt`: 3,450,062,241 bytes (~3.21 GiB)
- `mobileclip2_b.ts`: 253,794,476 bytes (~242 MiB)
- `yoloe-26l-seg.pt`: 79,417,413 bytes (~75.7 MiB)

These files are matched by the root `.gitignore` rules (`*.pt`, `*.ts`) and
must never be committed. GitHub rejects Git blobs over 100 MB and warns above
50 MB; avoid Git LFS for multi-GB checkpoints and use external hosting instead.

## 2. Input datasets and benchmark splits

Benchmark splits, raw media, gold annotations, and masks are **not included** in
this repository. Host them externally (Hugging Face Datasets, GitHub Releases,
S3, or an internal share) and place them locally according to the layout below.

### Expected layout

```text
data/
  raw_images/                 # default project.input_dir (images/videos, nested folders allowed)
  gui_selected_input/         # staged single-file inputs created by gui.py
  annotated_output/           # default project.output_dir (YOLO/COCO/preview/review queue)
  annotated_output_cricket/   # cricket config output
gold/
  <gold annotations>.json     # COCO-style gold labels for `autolabel eval --gt`
gold_mask/
  <mask files>                # optional gold masks for mask-subset evaluation
workspace/
  state.db                    # SQLite run state (auto-created)
  stage_cache/                # per-model & fused parquet predictions (auto-created)
  extracted_frames/           # video frames extracted during ingestion (auto-created)
```

### Config keys to point at your data

```yaml
project:
  input_dir: ./data/raw_images
  output_dir: ./data/annotated_output
  workspace_dir: ./workspace
  gold_dir: ./gold
  gold_mask_dir: ./gold_mask
```

### Benchmark split notes

- `gold.target_images: 400`, `gold.cv_folds: 5`, `gold.final_test_fold: true`
  and `gold.bootstrap_by: group_id` implement grouped train/val/test splits.
  Groups are derived from `ingest.group_by` (`source` = video/folder source).
- Keep each benchmark version immutable and record its source URL + checksum in
  your external dataset card. Never commit raw videos (`*.mp4`), extracted
  frames, or annotation dumps — they are ignored by `.gitignore`.
- To regenerate a benchmark locally, export accepted images from a clean run
  (`autolabel export`) and review them in CVAT/Label Studio before treating them
  as gold.

### Tiny sample data (committed)

`samples/images/` contains three synthetic 320×240 JPEGs generated by this
project (MIT licensed). `configs/sample_demo.yaml` points at them for a quick
smoke test of ingestion, fusion, tiering, and export without any external data.

## 3. Licensing summary

See [LICENSES.md](../LICENSES.md). In short: our code is MIT, third-party
weights keep their upstream licenses (SAM License, Ultralytics AGPL-3.0 /
Enterprise, Apple AMLR), and user datasets remain the user's responsibility.
