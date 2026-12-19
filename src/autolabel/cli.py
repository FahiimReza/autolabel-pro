from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from autolabel.config import load_config
from autolabel.state import StageStatus, StateManager

app = typer.Typer(name="autolabel", help="AutoLabel-Pro v2.3: Local Multi-Model Annotation Engine")
console = Console()


@app.command()
def doctor(
    config: Path = typer.Option(
        Path("configs/default_pipeline.yaml"), "--config", "-c", help="Path to pipeline YAML config."
    )
) -> None:
    """Check Python environment, CUDA GPU VRAM, core dependencies, and config validity."""
    table = Table(title="AutoLabel-Pro Environment Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details")

    table.add_row("Python", "OK", platform.python_version())

    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            name = torch.cuda.get_device_name(idx)
            total_gb = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
            status = "OK" if total_gb >= 10.0 else "WARN"
            table.add_row("CUDA GPU", status, f"{name} ({total_gb:.2f} GB VRAM, CUDA {torch.version.cuda})")
        else:
            table.add_row("CUDA GPU", "FAIL", "CUDA not available — install PyTorch with CUDA support")
    except ImportError:
        table.add_row("PyTorch", "FAIL", "torch not installed")

    for pkg in ("ultralytics", "transformers", "supervision", "ensemble_boxes", "sklearn", "pyarrow"):
        try:
            __import__(pkg)
            table.add_row(f"Package: {pkg}", "OK", "Installed")
        except ImportError:
            table.add_row(f"Package: {pkg}", "MISSING", "Run pip install -r requirements.txt")

    try:
        cfg = load_config(config)
        table.add_row("Config Schema", "OK", f"Loaded '{cfg.project.name}' ({len(cfg.ontology.classes)} classes)")
    except Exception as exc:
        table.add_row("Config Schema", "FAIL", str(exc))

    console.print(table)


@app.command()
def stats(
    config: Path = typer.Option(Path("configs/default_pipeline.yaml"), "--config", "-c")
) -> None:
    """Display current SQLite pipeline progress and EXPORT_HOLD counts."""
    cfg = load_config(config)
    db_path = cfg.project.workspace_dir / "state.db"
    if not db_path.exists():
        console.print(f"[yellow]No state database found at {db_path}.[/yellow]")
        raise typer.Exit(code=0)

    sm = StateManager(db_path)
    summary = sm.get_stats()
    sm.close()

    table = Table(title=f"Pipeline State: {cfg.project.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Count", justify="right", style="bold")

    for status, count in summary["status_counts"].items():
        table.add_row(f"Stage: {status}", str(count))
    table.add_row("EXPORT_HOLD (unresolved)", str(summary["export_hold_count"]))
    table.add_row("Human Reviewed", str(summary["human_reviewed_count"]))
    console.print(table)


@app.command(name="eval")
def evaluate_cmd(
    gt_json: Path = typer.Option(..., "--gt", help="Path to gold ground-truth JSON."),
    pred_json: Path = typer.Option(..., "--pred", help="Path to predictions JSON."),
    config: Path = typer.Option(Path("configs/default_pipeline.yaml"), "--config", "-c"),
    bootstrap_samples: int = typer.Option(1000, "--bootstrap", help="Bootstrap resamples."),
) -> None:
    """Evaluate predictions against the gold set with grouped 95% bootstrap CIs."""
    from autolabel.eval.evaluate import evaluate_dataset, load_eval_json

    cfg = load_config(config)
    classes = sorted({c.final for c in cfg.ontology.classes.values()})

    image_ids, group_map, gt_by_image = load_eval_json(gt_json)
    _, _, pred_by_image = load_eval_json(pred_json)

    results = evaluate_dataset(
        image_ids=image_ids,
        group_map=group_map,
        gt_by_image=gt_by_image,
        pred_by_image=pred_by_image,
        classes=classes,
        bootstrap_samples=bootstrap_samples,
    )

    table = Table(title=f"Gold Evaluation ({len(image_ids)} images, {bootstrap_samples} bootstraps)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold green")
    table.add_column("95% CI", justify="right")

    for metric, vals in results.items():
        table.add_row(metric, f"{vals['value']:.4f}", f"[{vals['ci_low']:.4f}, {vals['ci_high']:.4f}]")

    console.print(table)


@app.command()
def run(
    config: Path = typer.Option(Path("configs/default_pipeline.yaml"), "--config", "-c"),
    skip_sam: bool = typer.Option(False, "--skip-sam", help="Skip SAM 3 mask verification stage."),
    video_fps: float = typer.Option(1.0, "--video-fps", help="Frame extraction rate for videos."),
) -> None:
    """Run the full end-to-end AutoLabel-Pro pipeline sequentially on 12GB VRAM."""
    from autolabel.export.exporter import export_coco_split, export_yolo_split, write_yolo_data_yaml
    from autolabel.export.reporter import generate_run_report
    from autolabel.export.splitter import split_by_group
    from autolabel.fusion.consensus import fuse_image_detections
    from autolabel.fusion.tiering import apply_tiering_and_budget
    from autolabel.ingest.loader import discover_media
    from autolabel.ingest.quality_filter import filter_and_ingest
    from autolabel.models.base import build_prompt_lookup, save_predictions_parquet
    from autolabel.models.gdino_runner import GroundingDINORunner
    from autolabel.models.sam3_verifier import SAM3Verifier
    from autolabel.models.third_detector import OWLv2Runner
    from autolabel.models.yoloe_runner import YOLOERunner
    from autolabel.review.queue import export_review_queue

    cfg = load_config(config)
    ws = cfg.project.workspace_dir
    cache_dir = ws / "stage_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sm = StateManager(ws / "state.db")

    peak_vram: Dict[str, float] = {}

    try:
        # 1. Ingestion & Quality Filtering
        console.print("[bold cyan]Stage 1:[/bold cyan] Discovering media & applying quality filters...")
        items, corrupted = discover_media(
            cfg.project.input_dir, ws, group_by=cfg.ingest.group_by, video_fps=video_fps
        )
        if not items:
            console.print(f"[red]No valid images or videos found in {cfg.project.input_dir}[/red]")
            raise typer.Exit(code=1)

        filt = filter_and_ingest(
            items=items,
            state=sm,
            blur_threshold=cfg.ingest.blur_threshold,
            dedup_hamming_distance=cfg.ingest.dedup_hamming_distance,
            temporal_min_gap_frames=cfg.ingest.temporal_min_gap_frames,
        )
        console.print(
            f"  Scanned: {filt.total_scanned} | Accepted: {filt.accepted} | "
            f"Blur rejected: {filt.rejected_blur} | Dups: {filt.rejected_duplicate} | Corrupted: {len(corrupted)}"
        )

        ingested_rows = sm.get_by_status(StageStatus.INGESTED)
        if not ingested_rows:
            console.print("[yellow]No images passed ingestion filters. Stopping.[/yellow]")
            raise typer.Exit(code=0)

        prompts, prompt_lookup = build_prompt_lookup(cfg.ontology.classes)
        ontology_map = {k: v.final for k, v in cfg.ontology.classes.items()}
        final_classes = sorted(set(ontology_map.values()))

        # 2. Sequential GPU Detection (strict VRAM unload between models)
        runners = []
        if cfg.models.yoloe.enabled:
            runners.append(
                (
                    "yoloe",
                    StageStatus.YOLOE_DONE,
                    YOLOERunner(
                        weights=cfg.models.yoloe.weights,
                        conf_threshold=cfg.models.yoloe.conf_threshold,
                        device=cfg.project.device,
                        fp16=cfg.project.fp16,
                    ),
                )
            )
        if cfg.models.grounding_dino.enabled:
            runners.append(
                (
                    "grounding_dino",
                    StageStatus.GDINO_DONE,
                    GroundingDINORunner(
                        model_id=cfg.models.grounding_dino.model_id,
                        box_threshold=cfg.models.grounding_dino.box_threshold,
                        text_threshold=cfg.models.grounding_dino.text_threshold,
                        max_prompt_tokens=cfg.models.grounding_dino.max_prompt_tokens,
                        device=cfg.project.device,
                        fp16=cfg.project.fp16,
                    ),
                )
            )
        if cfg.models.detector_c.enabled:
            runners.append(
                (
                    "owlv2",
                    StageStatus.DETECTOR_C_DONE,
                    OWLv2Runner(
                        model_id=cfg.models.detector_c.model_id,
                        conf_threshold=cfg.models.detector_c.conf_threshold,
                        device=cfg.project.device,
                        fp16=cfg.project.fp16,
                    ),
                )
            )

        preds_by_model_and_img: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

        for model_name, stage_status, runner in runners:
            console.print(f"[bold cyan]Stage 2 ({model_name}):[/bold cyan] Loading & running inference...")
            runner.load(prompts, prompt_lookup)
            all_records = []
            by_img: Dict[str, List[Dict[str, Any]]] = {r["image_id"]: [] for r in ingested_rows}

            try:
                for row in ingested_rows:
                    recs = runner.predict(row["image_id"], Path(row["file_path"]))
                    all_records.extend(recs)
                    for rec in recs:
                        by_img[row["image_id"]].append(
                            {
                                "prompt_class": rec.prompt_class,
                                "bbox": [rec.x1, rec.y1, rec.x2, rec.y2],
                                "score": rec.score,
                            }
                        )
            finally:
                vram_gb = runner.unload()
                peak_vram[model_name] = vram_gb

            pq_path = save_predictions_parquet(all_records, cache_dir / f"{model_name}_preds.parquet")
            for row in ingested_rows:
                sm.update_status(row["image_id"], stage_status, cache_key=model_name, cache_path=str(pq_path))

            preds_by_model_and_img[model_name] = by_img
            console.print(f"  {model_name}: {len(all_records)} detections | Peak VRAM: {vram_gb:.2f} GB")

        # 3. WBF Consensus Fusion
        console.print("[bold cyan]Stage 3:[/bold cyan] Running WBF consensus fusion...")
        model_weights = (
            cfg.consensus.model_weights
            if isinstance(cfg.consensus.model_weights, dict)
            else {m: 1.0 for m in preds_by_model_and_img}
        )

        fused_by_img: Dict[str, List[Dict[str, Any]]] = {}
        for row in ingested_rows:
            iid = row["image_id"]
            per_img_models = {m: preds_by_model_and_img[m].get(iid, []) for m in preds_by_model_and_img}
            fused = fuse_image_detections(
                image_id=iid,
                detections_by_model=per_img_models,
                model_weights=model_weights,
                ontology_map=ontology_map,
                iou_threshold=cfg.consensus.iou_threshold,
                min_models_agree=min(cfg.consensus.min_models_agree, len(per_img_models)),
                solo_override_prob=cfg.consensus.solo_override_prob,
                min_box_area_ratio=cfg.consensus.min_box_area_ratio,
                max_box_area_ratio=cfg.consensus.max_box_area_ratio,
            )
            fused_by_img[iid] = [
                {
                    "final_class": f.final_class,
                    "prompt_class": f.prompt_class,
                    "bbox": f.bbox,
                    "score": f.fused_score,
                    "n_agree": f.n_agree,
                    "iou_spread": f.iou_spread,
                }
                for f in fused
            ]
            sm.update_status(iid, StageStatus.FUSED)

        # 4. SAM 3 Geometric Verification (optional)
        if cfg.models.sam3_verifier.enabled and not skip_sam:
            console.print("[bold cyan]Stage 4:[/bold cyan] Running SAM 3 geometric verification...")
            verifier = SAM3Verifier(
                weights=cfg.models.sam3_verifier.weights,
                device=cfg.project.device,
                fp16=cfg.project.fp16,
                min_box_mask_iou=cfg.verification.min_box_mask_iou,
                min_mask_area_ratio=cfg.verification.min_mask_area_ratio,
                min_largest_component=cfg.verification.min_largest_component,
                tighten_boxes=cfg.models.sam3_verifier.tighten_boxes,
                reuse_stage4_masks=cfg.models.sam3_verifier.reuse_stage4_masks,
            )
            verifier.load()
            try:
                for row in ingested_rows:
                    iid = row["image_id"]
                    dets = fused_by_img.get(iid, [])
                    if not dets:
                        continue
                    v_results = verifier.verify_boxes(Path(row["file_path"]), [d["bbox"] for d in dets])
                    for d, vr in zip(dets, v_results):
                        d["bbox"] = vr.tight_bbox
                        d["verified"] = vr.passed
                        if not vr.passed:
                            d["score"] = round(d["score"] * 0.65, 4)
                    sm.update_status(iid, StageStatus.VERIFIED)
            finally:
                peak_vram["sam3_verifier"] = verifier.unload()
                console.print(f"  SAM 3 Peak VRAM: {peak_vram['sam3_verifier']:.2f} GB")

        # Persist fused/verified detections for preview & re-export
        fused_rows = [
            {
                "image_id": iid,
                "final_class": d["final_class"],
                "score": d["score"],
                "n_agree": d["n_agree"],
                "x1": d["bbox"][0],
                "y1": d["bbox"][1],
                "x2": d["bbox"][2],
                "y2": d["bbox"][3],
            }
            for iid, dets in fused_by_img.items()
            for d in dets
        ]
        pd.DataFrame(
            fused_rows,
            columns=["image_id", "final_class", "score", "n_agree", "x1", "y1", "x2", "y2"],
        ).to_parquet(cache_dir / "fused_preds.parquet", index=False)

        # 5. Tiering, Review Budget & EXPORT_HOLD
        console.print("[bold cyan]Stage 5:[/bold cyan] Applying tiering & overflow protection...")
        acc_thr = cfg.tiering.auto_accept_score if isinstance(cfg.tiering.auto_accept_score, float) else 0.85
        rej_thr = cfg.tiering.auto_reject_score if isinstance(cfg.tiering.auto_reject_score, float) else 0.30
        max_boxes = cfg.tiering.max_boxes_per_image if isinstance(cfg.tiering.max_boxes_per_image, int) else None

        image_ids = [r["image_id"] for r in ingested_rows]
        tiered_results, tier_summary = apply_tiering_and_budget(
            image_ids=image_ids,
            detections_by_image=fused_by_img,
            auto_accept_score=acc_thr,
            auto_reject_score=rej_thr,
            review_budget_pct=cfg.tiering.review_budget_pct,
            review_ranking=cfg.tiering.review_ranking,
            overflow_policy=cfg.tiering.overflow_policy,
            zero_det_audit_pct=cfg.tiering.zero_det_audit_pct,
            accept_audit_pct=cfg.tiering.accept_audit_pct,
            max_boxes_per_image=max_boxes,
        )

        export_anns: Dict[str, List[Dict[str, Any]]] = {}
        for row in ingested_rows:
            iid = row["image_id"]
            tr = tiered_results[iid]
            export_anns[iid] = tr.accepted
            sm.update_status(iid, StageStatus.TIERED)
            sm.set_export_hold(iid, hold=tr.export_hold, reason=tr.hold_reason)

        # 6. Review Queue Export
        queue_dir, q_count = export_review_queue(
            images=ingested_rows,
            tiered_results=tiered_results,
            class_names=final_classes,
            output_dir=cfg.project.output_dir,
            target=cfg.export.review_target,
        )
        console.print(f"  Review queue exported: {q_count} images -> {queue_dir}")

        # 7. Group-Aware Split & Clean Export (refuses EXPORT_HOLD)
        console.print("[bold cyan]Stage 6:[/bold cyan] Exporting clean train/val dataset...")
        exportable_rows = sm.get_exportable_images()
        train_imgs, val_imgs = split_by_group(exportable_rows, train_ratio=cfg.split.train_val_split)

        if "yolo" in cfg.export.formats:
            n_tr = export_yolo_split("train", train_imgs, export_anns, final_classes, cfg.project.output_dir, cfg.export.skip_export_hold)
            n_va = export_yolo_split("val", val_imgs, export_anns, final_classes, cfg.project.output_dir, cfg.export.skip_export_hold)
            yaml_path = write_yolo_data_yaml(final_classes, cfg.project.output_dir)
            console.print(f"  YOLO exported: {n_tr} train / {n_va} val -> {yaml_path}")

        if "coco" in cfg.export.formats:
            tr_coco = export_coco_split("train", train_imgs, export_anns, final_classes, cfg.project.output_dir, cfg.export.skip_export_hold)
            va_coco = export_coco_split("val", val_imgs, export_anns, final_classes, cfg.project.output_dir, cfg.export.skip_export_hold)
            console.print(f"  COCO exported: {tr_coco.name}, {va_coco.name}")

        for row in exportable_rows:
            sm.update_status(row["image_id"], StageStatus.EXPORTED)

        # 8. Run Report
        _, md_report = generate_run_report(
            project_name=cfg.project.name,
            tiering_summary=tier_summary,
            output_dir=cfg.project.output_dir,
            peak_vram_by_stage=peak_vram,
        )
        console.print(f"\n[bold green]Done![/bold green] Report written to: {md_report}")

    finally:
        sm.close()


@app.command()
def preview(
    config: Path = typer.Option(Path("configs/default_pipeline.yaml"), "--config", "-c"),
    max_images: int = typer.Option(20, "--max-images", help="Maximum images to render."),
    min_score: float = typer.Option(0.30, "--min-score", help="Minimum box score to draw."),
) -> None:
    """Render fused bounding boxes onto images for quick visual inspection."""
    import cv2

    cfg = load_config(config)
    fused_pq = cfg.project.workspace_dir / "stage_cache" / "fused_preds.parquet"
    db_path = cfg.project.workspace_dir / "state.db"

    if not fused_pq.exists() or not db_path.exists():
        console.print("[red]No fused predictions found. Run `autolabel run` first.[/red]")
        raise typer.Exit(code=1)

    df = pd.read_parquet(fused_pq)
    sm = StateManager(db_path)
    try:
        rows = sm.conn.execute("SELECT image_id, file_path FROM images").fetchall()
    finally:
        sm.close()

    acc_thr = cfg.tiering.auto_accept_score if isinstance(cfg.tiering.auto_accept_score, float) else 0.85
    out_dir = cfg.project.output_dir / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    for row in rows[:max_images]:
        iid = row["image_id"]
        src_path = Path(row["file_path"])
        if not src_path.exists():
            continue

        img = cv2.imread(str(src_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        scale = max(w, h) / 1000.0
        thickness = max(2, int(round(2.5 * scale)))
        font_scale = max(0.55, 0.65 * scale)

        sub = df[(df["image_id"] == iid) & (df["score"] >= min_score)]
        for _, det in sub.iterrows():
            x1, y1 = int(det["x1"] * w), int(det["y1"] * h)
            x2, y2 = int(det["x2"] * w), int(det["y2"] * h)
            score = float(det["score"])
            color = (0, 200, 0) if score >= acc_thr else (0, 180, 255)
            label = f"{det['final_class']} {score:.2f} (n={int(det['n_agree'])})"

            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            ty = max(th + 6, y1)
            cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
            cv2.putText(
                img,
                label,
                (x1 + 3, ty - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                max(1, thickness // 2),
                cv2.LINE_AA,
            )

        dst = out_dir / f"{iid}_{src_path.name}"
        cv2.imwrite(str(dst), img)
        rendered += 1

    console.print(f"[bold green]Rendered {rendered} preview image(s) to:[/bold green] {out_dir}")


@app.command(name="review-import")
def review_import_cmd(
    coco_json: Path = typer.Option(..., "--coco", help="Corrected COCO annotations.json from CVAT/Label Studio."),
    manifest: Optional[Path] = typer.Option(None, "--manifest", help="Path to review_manifest.json."),
    reviewer: str = typer.Option("local", "--reviewer", help="Reviewer name."),
    config: Path = typer.Option(Path("configs/default_pipeline.yaml"), "--config", "-c"),
) -> None:
    """Import human review corrections and clear EXPORT_HOLD flags."""
    from autolabel.review.queue import import_review_corrections

    cfg = load_config(config)
    sm = StateManager(cfg.project.workspace_dir / "state.db")
    try:
        manifest_path = manifest or (cfg.project.output_dir / "review_queue" / "review_manifest.json")
        count = import_review_corrections(coco_json, sm, manifest_path=manifest_path, reviewer=reviewer)
        console.print(f"[bold green]Imported {count} reviewed images and cleared EXPORT_HOLD.[/bold green]")
    finally:
        sm.close()


@app.command(name="export")
def export_cmd(
    config: Path = typer.Option(Path("configs/default_pipeline.yaml"), "--config", "-c"),
) -> None:
    """Export all unblocked (non-EXPORT_HOLD) images to YOLO/COCO using human overrides + accepted boxes."""
    from autolabel.export.exporter import export_coco_split, export_yolo_split, write_yolo_data_yaml
    from autolabel.export.splitter import split_by_group

    cfg = load_config(config)
    db_path = cfg.project.workspace_dir / "state.db"
    if not db_path.exists():
        console.print(f"[red]No state database found at {db_path}. Run `autolabel run` first.[/red]")
        raise typer.Exit(code=1)

    sm = StateManager(db_path)
    try:
        exportable_rows = sm.get_exportable_images()
        if not exportable_rows:
            console.print("[yellow]No exportable images found (all images are on EXPORT_HOLD or rejected).[/yellow]")
            raise typer.Exit(code=0)

        overrides: Dict[str, List[Dict[str, Any]]] = {}
        try:
            ov_rows = sm.conn.execute("SELECT image_id, annotations_json FROM human_overrides").fetchall()
            for r in ov_rows:
                payload = json.loads(r["annotations_json"])
                anns = payload.get("annotations", payload) if isinstance(payload, dict) else payload
                overrides[r["image_id"]] = anns
        except Exception:
            pass

        fused_pq = cfg.project.workspace_dir / "stage_cache" / "fused_preds.parquet"
        acc_thr = cfg.tiering.auto_accept_score if isinstance(cfg.tiering.auto_accept_score, float) else 0.85
        fused_by_img: Dict[str, List[Dict[str, Any]]] = {}
        if fused_pq.exists():
            df = pd.read_parquet(fused_pq)
            df = df[df["score"] >= acc_thr]
            for _, det in df.iterrows():
                fused_by_img.setdefault(det["image_id"], []).append(
                    {
                        "final_class": det["final_class"],
                        "bbox": [float(det["x1"]), float(det["y1"]), float(det["x2"]), float(det["y2"])],
                        "score": float(det["score"]),
                    }
                )

        export_anns: Dict[str, List[Dict[str, Any]]] = {}
        for row in exportable_rows:
            iid = row["image_id"]
            export_anns[iid] = overrides[iid] if iid in overrides else fused_by_img.get(iid, [])

        final_classes = sorted({v.final for v in cfg.ontology.classes.values()})
        train_imgs, val_imgs = split_by_group(exportable_rows, train_ratio=cfg.split.train_val_split)

        if "yolo" in cfg.export.formats:
            n_tr = export_yolo_split("train", train_imgs, export_anns, final_classes, cfg.project.output_dir, cfg.export.skip_export_hold)
            n_va = export_yolo_split("val", val_imgs, export_anns, final_classes, cfg.project.output_dir, cfg.export.skip_export_hold)
            yaml_path = write_yolo_data_yaml(final_classes, cfg.project.output_dir)
            console.print(f"[bold green]YOLO exported:[/bold green] {n_tr} train / {n_va} val -> {yaml_path}")

        if "coco" in cfg.export.formats:
            tr_coco = export_coco_split("train", train_imgs, export_anns, final_classes, cfg.project.output_dir, cfg.export.skip_export_hold)
            va_coco = export_coco_split("val", val_imgs, export_anns, final_classes, cfg.project.output_dir, cfg.export.skip_export_hold)
            console.print(f"[bold green]COCO exported:[/bold green] {tr_coco.name}, {va_coco.name}")

        for row in exportable_rows:
            sm.update_status(row["image_id"], StageStatus.EXPORTED)
    finally:
        sm.close()


@app.command()
def selftrain(
    config: Path = typer.Option(Path("configs/default_pipeline.yaml"), "--config", "-c"),
    epochs: int = typer.Option(30, "--epochs", help="Epochs per self-training round."),
    batch: int = typer.Option(8, "--batch", help="Batch size (8 fits comfortably in 12GB VRAM)."),
    imgsz: int = typer.Option(640, "--imgsz", help="Training image size."),
) -> None:
    """Run the YOLO11m self-training loop on the clean exported YOLO dataset."""
    from autolabel.train.selftrain import run_self_training_loop

    cfg = load_config(config)
    data_yaml = cfg.project.output_dir / "yolo" / "data.yaml"
    history = run_self_training_loop(
        data_yaml=data_yaml,
        base_model=cfg.selftrain.model,
        project_dir=cfg.project.workspace_dir,
        max_rounds=cfg.selftrain.max_rounds,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=cfg.project.device,
        fp16=cfg.project.fp16,
    )

    table = Table(title="Self-Training Results")
    table.add_column("Round", justify="right")
    table.add_column("mAP@50", justify="right", style="green")
    table.add_column("mAP@50:95", justify="right")
    table.add_column("Peak VRAM (GB)", justify="right")
    table.add_column("Best Weights")

    for r in history:
        table.add_row(str(r.round_idx), f"{r.map50:.4f}", f"{r.map50_95:.4f}", f"{r.peak_vram_gb:.2f}", str(r.weights_path))
    console.print(table)


if __name__ == "__main__":
    app()
