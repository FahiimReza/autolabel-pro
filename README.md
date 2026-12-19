# AutoLabel-Pro

Local, offline multi-model automated object annotation pipeline: ingest
images/videos, run open-vocabulary detectors sequentially on a single GPU, fuse
with WBF consensus, verify masks with SAM 3, tier predictions into
auto-accept / review / reject, and export clean YOLO + COCO datasets without
leaking `EXPORT_HOLD` images.

## Architecture overview

```text
Media (images/videos)
   │  Stage 1 — Ingest & quality filter (blur + pHash dedup, SQLite state)
   ▼
Sequential detectors (one model on GPU at a time, unloaded after each stage)
   ├─ YOLOE (yoloe-26l-seg.pt + mobileclip2_b.ts)
   ├─ Grounding DINO (IDEA-Research/grounding-dino-base)
   └─ OWLv2 (google/owlv2-base-patch16-ensemble)
   │  Stage 3 — Weighted Box Fusion (WBF) + ontology mapping
   ▼
Stage 4 — SAM 3 geometric verification (sam3.pt): box↔mask IoU, mask area,
           largest-component ratio, optional box tightening
   ▼
Stage 5 — Tiering & review budget: auto-accept / review queue / auto-reject,
           overflow → EXPORT_HOLD (partial labels are never exported)
   ▼
Stage 6 — Group-aware split + clean export (YOLO / COCO) + run report
```

Key modules (`src/autolabel/`):

| Module | Responsibility |
| --- | --- |
| `cli.py` | Typer CLI (`doctor`, `run`, `preview`, `stats`, `eval`, `review-import`, `export`, `selftrain`) |
| `config.py` | Pydantic schema for pipeline YAML configs |
| `state.py` | SQLite state machine, human overrides, `EXPORT_HOLD` tracking |
| `ingest/` | Media discovery, video frame extraction, blur + pHash quality filters |
| `models/` | YOLOE, Grounding DINO, OWLv2 runners; SAM 3 mask verifier & geometry metrics |
| `fusion/` | WBF consensus, calibration, logistic combiner, tiering/review budget |
| `review/` | CVAT/Label Studio-friendly review queue export + correction import |
| `eval/` | Grouped bootstrap CIs, leak-free folds, independence checks |
| `export/` | YOLO/COCO exporters, group splitter, JSON/Markdown run report |
| `train/` | YOLO11m self-training loop on exported clean labels |

## Hardware & VRAM notes

- Designed for a **single CUDA GPU with ~10–12 GB VRAM** (`autolabel doctor`
  checks >= 10 GB and reports peak VRAM per stage in `run_report.*`).
- Models are loaded **sequentially** and explicitly unloaded (`torch.cuda.empty_cache()`)
  between stages, so peak VRAM is the largest single model, not the sum.
- SAM 3 checkpoint is ~3.2 GB on disk; running in FP16 is enabled by default
  (`project.fp16: true`). CPU fallback works for small runs/tests but is slow.
- `autolabel selftrain --batch 8 --imgsz 640` is tuned for ~12 GB VRAM.
- Inference weights and Hugging Face caches are never committed to git.

## Setup

Requires Python >= 3.11 (tested with 3.12) and Git.

```powershell
git clone https://github.com/FahiimReza/autolabel-pro.git
cd autolabel-pro

py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
# Install CUDA PyTorch first (adjust cu124 to your driver/CUDA):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install the package + GUI/dev extras
pip install -e ".[gui,dev]"
# or: pip install -r requirements.txt && pip install -e . --no-deps
```

Verify the environment:

```powershell
autolabel doctor -c configs/default_pipeline.yaml
```

## Model weights & datasets (external)

No weights or datasets are stored in this repository. Fetch them into the
repository root (or point configs at your own paths):

```powershell
python scripts/fetch_weights.py             # yoloe, mobileclip2_b.ts, sam3.pt (gated)
python scripts/fetch_weights.py --only yoloe mobileclip
```

| File | Size | Source | License |
| --- | ---: | --- | --- |
| `sam3.pt` | ~3.2 GB | Gated: <https://huggingface.co/facebook/sam3> (accept license, set `HF_TOKEN`) | SAM License |
| `yoloe-26l-seg.pt` | ~76 MB | <https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26l-seg.pt> | Ultralytics AGPL-3.0 / Enterprise |
| `mobileclip2_b.ts` | ~242 MB | Ultralytics assets / <https://huggingface.co/apple/MobileCLIP2-B> | Apple AMLR |

Full details, manual download commands, data layout, and benchmark split
instructions: [`docs/WEIGHTS_AND_DATA.md`](docs/WEIGHTS_AND_DATA.md) and
[`LICENSES.md`](LICENSES.md).

> Never commit `*.pt`, `*.ts`, videos, parquet caches, or `workspace*/` — the
> root `.gitignore` excludes them. GitHub blocks objects > 100 MB.

## Usage

### CLI

All commands accept `--config <path>` (default `configs/default_pipeline.yaml`).

```powershell
autolabel doctor   -c configs/sample_demo.yaml
autolabel run      -c configs/sample_demo.yaml --video-fps 5
autolabel run      -c configs/sample_demo.yaml --skip-sam        # skip SAM 3 stage
autolabel preview  -c configs/sample_demo.yaml --max-images 20 --min-score 0.30
autolabel stats    -c configs/sample_demo.yaml
autolabel eval     --gt gold/gold.json --pred data/annotated_output/coco/instances_val.json --config configs/sample_demo.yaml
autolabel review-import --coco corrected.json --manifest data/annotated_output/review_queue/review_manifest.json -c configs/default_pipeline.yaml
autolabel export   -c configs/sample_demo.yaml
autolabel selftrain -c configs/sample_demo.yaml --epochs 30 --batch 8 --imgsz 640
```

`configs/sample_demo.yaml` runs on the committed synthetic JPEGs in
`samples/images/`; `configs/default_pipeline.yaml` and
`configs/cricket_test.yaml` target `data/raw_images` / `data/gui_selected_input`.

### GUI (`gui.py`)

Gradio "ComfyNode Studio" for picking a config, staging a single input file
into `data/gui_selected_input`, editing ontology/threshold nodes (writes back
to YAML), queueing `run` + `preview` subprocesses, and filtering/inspecting
preview frames:

```powershell
python gui.py
```

## Folder structure

```text
autolabel-pro/
├── configs/                  # pipeline YAMLs (default, cricket_test, sample_demo)
├── docs/                     # WEIGHTS_AND_DATA.md and docs assets
├── samples/images/           # tiny synthetic MIT-licensed JPEG samples
├── scripts/fetch_weights.py  # downloads external model weights
├── src/autolabel/            # installable package (CLI + pipeline modules)
├── tests/                    # unit tests (pytest, 12 tests)
├── gui.py                    # Gradio UI
├── .github/workflows/ci.yml  # lint + unit tests
├── .gitignore                # excludes weights, media, data, workspaces, venv, caches
├── pyproject.toml            # packaging, deps, pytest/ruff config
├── requirements.txt          # pip requirements (includes GUI)
├── LICENSE                   # MIT (original code)
├── LICENSES.md               # third-party weight/library license notices
└── README.md
```

Generated locally at runtime and ignored by git: `data/`, `gold/`,
`gold_mask/`, `workspace/`, `workspace_cricket/`, `workspace_sample/`,
`venv/`, `.cache/`, `.pytest_cache/`.

## Tests & lint

```powershell
pytest
ruff check src tests gui.py scripts
```

CI runs the same checks on CPU PyTorch.

## License

Original code is MIT licensed (see [`LICENSE`](LICENSE)). Third-party models
and libraries retain their own terms; see [`LICENSES.md`](LICENSES.md).
