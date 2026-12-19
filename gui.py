import os
import shutil
import subprocess
import sys
from pathlib import Path

import gradio as gr
import pandas as pd
import yaml

ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw_images"
STAGED_INPUT_DIR = ROOT / "data" / "gui_selected_input"


def list_configs():
    cfg_dir = ROOT / "configs"
    if cfg_dir.exists():
        cfgs = sorted([str(p.relative_to(ROOT)) for p in cfg_dir.glob("*.yaml")])
        if cfgs:
            return cfgs
    return ["configs/cricket_test.yaml"]


def list_specific_inputs():
    items = ["[Use entire data/raw_images folder]"]
    if RAW_DIR.exists():
        for p in sorted(RAW_DIR.rglob("*")):
            if p.is_file() and p.suffix.lower() in {
                ".mp4",
                ".mov",
                ".avi",
                ".mkv",
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
            }:
                items.append(str(p.relative_to(ROOT)))
    return items


def resolve_path(path_str):
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


def load_cfg_dict(cfg_path):
    if not cfg_path:
        return {}
    p = resolve_path(cfg_path)
    if not p.exists():
        return {}
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def prepare_specific_input(selected_input, uploaded_files):
    STAGED_INPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in STAGED_INPUT_DIR.iterdir():
        if old.is_file():
            old.unlink()
        elif old.is_dir():
            shutil.rmtree(old)

    copied = []
    if uploaded_files:
        files_list = uploaded_files if isinstance(uploaded_files, list) else [uploaded_files]
        for f in files_list:
            src = Path(f)
            if src.exists():
                dst = STAGED_INPUT_DIR / src.name
                shutil.copy2(src, dst)
                copied.append(dst.name)

    if not copied and selected_input and selected_input != "[Use entire data/raw_images folder]":
        src = resolve_path(selected_input)
        if src.exists() and src.is_file():
            dst = STAGED_INPUT_DIR / src.name
            shutil.copy2(src, dst)
            copied.append(dst.name)

    if copied:
        return (
            str(STAGED_INPUT_DIR.relative_to(ROOT)),
            f"Staged ONLY in data/gui_selected_input (original raw_images untouched): {', '.join(copied)}",
        )
    return "./data/raw_images", "Using full ./data/raw_images directory (no files modified)"


def clear_preview_dir(cfg_path):
    cfg = load_cfg_dict(cfg_path)
    out_raw = cfg.get("project", {}).get("output_dir", "./data/annotated_output")
    preview_dir = resolve_path(out_raw) / "preview"
    if preview_dir.exists():
        for f in preview_dir.iterdir():
            if f.is_file():
                f.unlink()
    return f"Cleared preview images in {preview_dir}"


def load_fused_df(cfg):
    ws_raw = cfg.get("project", {}).get("workspace_dir", "./workspace")
    ws_dir = resolve_path(ws_raw)
    pq_path = ws_dir / "stage_cache" / "fused_preds.parquet"
    if not pq_path.exists():
        return pd.DataFrame(), pq_path
    try:
        return pd.read_parquet(pq_path), pq_path
    except Exception:
        return pd.DataFrame(), pq_path


def filter_preview_images(cfg_path, class_filter="all", name_filter="", min_score=0.0):
    cfg = load_cfg_dict(cfg_path)
    out_raw = cfg.get("project", {}).get("output_dir", "./data/annotated_output")
    preview_dir = resolve_path(out_raw) / "preview"
    if not preview_dir.exists():
        return [], f"No preview folder yet at {preview_dir}"

    imgs = sorted(preview_dir.glob("*.jpg"), key=os.path.getmtime, reverse=True)
    q = (name_filter or "").strip().lower()
    if q:
        imgs = [img for img in imgs if q in img.name.lower()]

    df, _ = load_fused_df(cfg)
    use_class_or_score_filter = (class_filter and class_filter != "all") or (float(min_score) > 0.0)

    if use_class_or_score_filter and not df.empty and "image_id" in df.columns:
        sub = df.copy()
        if "score" in sub.columns:
            sub = sub[sub["score"] >= float(min_score)]
        if class_filter and class_filter != "all" and "final_class" in sub.columns:
            sub = sub[sub["final_class"] == class_filter]

        allowed_ids = [str(x).lower() for x in sub["image_id"].dropna().unique().tolist()]
        if not allowed_ids:
            return [], f"0 previews match class='{class_filter}' with score >= {min_score}"

        imgs = [
            img
            for img in imgs
            if any(img.name.lower().startswith(aid) or aid in img.name.lower() for aid in allowed_ids)
        ]

    matched = [str(img) for img in imgs]
    return matched, f"Showing {len(matched)} preview(s) | class={class_filter} | min_score={min_score}"


def match_frame_rows(df, img_name):
    if df.empty or not img_name:
        return pd.DataFrame()
    lower_name = img_name.lower()
    rows = pd.DataFrame()
    if "image_id" in df.columns:
        rows = df[df["image_id"].astype(str).str.lower().apply(lambda iid: iid and (lower_name.startswith(iid) or iid in lower_name))]
    if rows.empty and "source_path" in df.columns:
        stem = Path(img_name).stem.lower()
        rows = df[df["source_path"].astype(str).str.lower().apply(lambda sp: stem and stem in Path(sp).stem.lower())]
    return rows


def inspect_specific_output(cfg_path, selected_image_path, class_filter="all"):
    cfg = load_cfg_dict(cfg_path)
    out_dir = resolve_path(cfg.get("project", {}).get("output_dir", "./data/annotated_output"))
    df, pq_path = load_fused_df(cfg)

    info_lines = [
        f"Config: {cfg_path}",
        f"Input Dir: {cfg.get('project', {}).get('input_dir', './data/raw_images')}",
        f"Output Dir: {out_dir}",
        f"Fused Parquet: {pq_path} ({'exists' if pq_path.exists() else 'missing'})",
    ]

    if not selected_image_path:
        info_lines.append("\nNo preview image selected.")
        return "\n".join(info_lines)

    img_name = Path(selected_image_path).name
    info_lines.append(f"\nSelected Preview: {img_name}")

    frame_rows = match_frame_rows(df, img_name)
    if frame_rows.empty:
        info_lines.append("Detections in fused_preds.parquet: 0 rows (no detections passed for this image in this run).")
        return "\n".join(info_lines)

    cols = [c for c in ["final_class", "score", "n_agree", "x1", "y1", "x2", "y2"] if c in frame_rows.columns]
    if class_filter and class_filter != "all" and "final_class" in frame_rows.columns:
        filtered_rows = frame_rows[frame_rows["final_class"] == class_filter]
        info_lines.append(f"\nMatching '{class_filter}' rows ({len(filtered_rows)}):")
        if not filtered_rows.empty:
            info_lines.append(filtered_rows[cols].round(4).to_string(index=False))
        else:
            info_lines.append("None for this class filter.")
        info_lines.append(f"\nAll detections on this frame ({len(frame_rows)}):")
        info_lines.append(frame_rows[cols].round(4).to_string(index=False))
    else:
        info_lines.append(f"\nDetections on this frame ({len(frame_rows)}):")
        info_lines.append(frame_rows[cols].round(4).to_string(index=False))

    return "\n".join(info_lines)


def on_gallery_select(cfg_path, cls_filter, evt: gr.SelectData = None):
    img_path = None
    if evt is not None:
        val = getattr(evt, "value", None)
        if isinstance(val, dict):
            if isinstance(val.get("image"), dict):
                img_path = val["image"].get("path")
            elif isinstance(val.get("path"), str):
                img_path = val["path"]
        elif isinstance(val, (list, tuple)) and val:
            first = val[0]
            if isinstance(first, dict):
                img_path = first.get("path") or (first.get("image") or {}).get("path")
            elif isinstance(first, str):
                img_path = first
        elif isinstance(val, str):
            img_path = val

    return inspect_specific_output(cfg_path, img_path, cls_filter)


def apply_output_filter_ui(cfg_path, cls_filter, name_filter, min_score):
    imgs, status_msg = filter_preview_images(cfg_path, cls_filter, name_filter, min_score)
    first_img = imgs[0] if imgs else None
    details = inspect_specific_output(cfg_path, first_img, cls_filter)
    details = f"{status_msg}\n\n{details}"
    return gr.update(value=imgs), gr.update(value=details)


def load_state_from_yaml(cfg_path):
    cfg = load_cfg_dict(cfg_path)
    classes = cfg.get("ontology", {}).get("classes") or {}
    models = cfg.get("models") or {}
    cons = cfg.get("consensus") or {}
    ver = cfg.get("verification") or {}
    tier = cfg.get("tiering") or {}

    class_lines = []
    if isinstance(classes, dict):
        for cname, cdata in classes.items():
            if isinstance(cdata, dict):
                prompts = ", ".join(str(x) for x in (cdata.get("prompts") or []))
                final = str(cdata.get("final") or cname)
                class_lines.append(f"{cname} -> {final}: {prompts}")

    yoloe = models.get("yoloe") or {}
    gdino = models.get("grounding_dino") or {}
    owl = models.get("detector_c") or {}
    sam3 = models.get("sam3_verifier") or {}
    input_dir_val = str(cfg.get("project", {}).get("input_dir", "./data/raw_images"))

    imgs, status_msg = filter_preview_images(cfg_path, "all", "", 0.0)
    first_img = imgs[0] if imgs else None
    out_summary = f"{status_msg}\n\n{inspect_specific_output(cfg_path, first_img, 'all')}"

    return (
        gr.update(value=input_dir_val),
        gr.update(value="\n".join(class_lines)),
        gr.update(value=bool(yoloe.get("enabled", True))),
        gr.update(value=float(yoloe.get("conf_threshold", 0.15))),
        gr.update(value=bool(gdino.get("enabled", True))),
        gr.update(value=float(gdino.get("box_threshold", 0.20))),
        gr.update(value=bool(owl.get("enabled", True))),
        gr.update(value=float(owl.get("conf_threshold", 0.15))),
        gr.update(value=float(cons.get("min_box_area_ratio", 0.0001))),
        gr.update(value=int(cons.get("min_models_agree", 2))),
        gr.update(value=bool(sam3.get("enabled", True))),
        gr.update(value=float(ver.get("min_box_mask_iou", 0.65))),
        gr.update(value=float(tier.get("auto_accept_score", 0.28))),
        gr.update(value=imgs),
        gr.update(value=out_summary),
    )


def save_nodes_to_yaml(
    cfg_path,
    input_dir_val,
    ontology_text,
    yoloe_on,
    yoloe_conf,
    gdino_on,
    gdino_box,
    owl_on,
    owl_conf,
    min_area,
    min_agree,
    sam3_on,
    sam3_iou,
    auto_accept,
):
    p = resolve_path(cfg_path)
    cfg = load_cfg_dict(cfg_path)

    if input_dir_val and str(input_dir_val).strip():
        cfg.setdefault("project", {})["input_dir"] = str(input_dir_val).strip()

    parsed_classes = {}
    for raw_line in (ontology_text or "").splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        head, prompts_str = line.split(":", 1)
        if "->" in head:
            cname, final = [x.strip() for x in head.split("->", 1)]
        else:
            cname = final = head.strip()
        prompts = [x.strip() for x in prompts_str.split(",") if x.strip()]
        if cname and prompts:
            parsed_classes[cname] = {"prompts": prompts, "final": final}

    if parsed_classes:
        cfg.setdefault("ontology", {})["classes"] = parsed_classes

    models = cfg.setdefault("models", {})
    models.setdefault("yoloe", {})["enabled"] = bool(yoloe_on)
    models["yoloe"]["conf_threshold"] = float(yoloe_conf)
    models.setdefault("grounding_dino", {})["enabled"] = bool(gdino_on)
    models["grounding_dino"]["box_threshold"] = float(gdino_box)
    models.setdefault("detector_c", {})["enabled"] = bool(owl_on)
    models["detector_c"]["conf_threshold"] = float(owl_conf)
    models.setdefault("sam3_verifier", {})["enabled"] = bool(sam3_on)

    cons = cfg.setdefault("consensus", {})
    cons["min_box_area_ratio"] = float(min_area)
    cons["min_models_agree"] = int(min_agree)

    ver = cfg.setdefault("verification", {})
    ver["min_box_mask_iou"] = float(sam3_iou)

    tier = cfg.setdefault("tiering", {})
    tier["auto_accept_score"] = float(auto_accept)
    if isinstance(tier.get("auto_reject_score"), (int, float)) and tier["auto_reject_score"] >= float(auto_accept):
        tier["auto_reject_score"] = round(max(0.05, float(auto_accept) - 0.10), 2)

    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return f"Synced -> {cfg_path} (input_dir: {cfg['project'].get('input_dir')})"


def queue_prompt(
    cfg_path,
    input_dir_val,
    video_fps,
    max_images,
    min_score,
    class_filter,
    name_filter,
    clear_old_previews,
    ontology_text,
    yoloe_on,
    yoloe_conf,
    gdino_on,
    gdino_box,
    owl_on,
    owl_conf,
    min_area,
    min_agree,
    sam3_on,
    sam3_iou,
    auto_accept,
):
    status_msg = save_nodes_to_yaml(
        cfg_path,
        input_dir_val,
        ontology_text,
        yoloe_on,
        yoloe_conf,
        gdino_on,
        gdino_box,
        owl_on,
        owl_conf,
        min_area,
        min_agree,
        sam3_on,
        sam3_iou,
        auto_accept,
    )
    logs = [f"[ComfyGraph] {status_msg}"]
    if clear_old_previews:
        logs.append(f"[ComfyGraph] {clear_preview_dir(cfg_path)}")

    cmds = [
        [sys.executable, "-m", "autolabel.cli", "run", "--config", cfg_path, "--video-fps", str(video_fps)],
        [
            sys.executable,
            "-m",
            "autolabel.cli",
            "preview",
            "--config",
            cfg_path,
            "--max-images",
            str(int(max_images)),
            "--min-score",
            str(min_score),
        ],
    ]
    for cmd in cmds:
        logs.append(f"$ {' '.join(cmd)}")
        yield "\n".join(logs[-120:]), [], ""
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            logs.append(line.rstrip())
            yield "\n".join(logs[-120:]), [], ""
        proc.wait()
        if proc.returncode != 0:
            imgs, status_msg_f = filter_preview_images(cfg_path, class_filter, name_filter, min_score)
            details = f"{status_msg_f}\n\n{inspect_specific_output(cfg_path, imgs[0] if imgs else None, class_filter)}"
            logs.append(f"\n[Stopped with exit code {proc.returncode}]")
            yield "\n".join(logs[-120:]), imgs, details
            return

    imgs, status_msg_f = filter_preview_images(cfg_path, class_filter, name_filter, min_score)
    details = f"{status_msg_f}\n\n{inspect_specific_output(cfg_path, imgs[0] if imgs else None, class_filter)}"
    logs.append("\n[ComfyGraph] Queue complete.")
    yield "\n".join(logs[-120:]), imgs, details


COMFY_CANVAS_HTML = """
<div id="comfy-wrap" style="position:relative;width:100%;height:340px;background:#14161b;background-image:radial-gradient(#2a2f3a 1px, transparent 1px);background-size:18px 18px;border:1px solid #2d323e;border-radius:10px;overflow:hidden;font-family:ui-sans-serif,system-ui,sans-serif;user-select:none;">
  <div style="position:absolute;top:10px;left:12px;z-index:10;background:#1e222b;color:#cbd5e1;padding:5px 10px;border-radius:6px;font-size:12px;border:1px solid #333947;">
    Drag nodes to arrange workflow • Specific Input -> Ensemble -> Consensus/SAM3 -> Filtered Output
  </div>
  <svg id="comfy-wires" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;"></svg>
  <div id="comfy-nodes" style="position:absolute;inset:0;"></div>
</div>
"""

COMFY_JS = """
() => {
  const wrap = document.getElementById("comfy-wrap");
  const svg = document.getElementById("comfy-wires");
  const layer = document.getElementById("comfy-nodes");
  if (!wrap || !svg || !layer || layer.dataset.initialized === "1") return;
  layer.dataset.initialized = "1";

  const nodes = [
    { id: "media", title: "1. Specific Input", color: "#2563eb", x: 24, y: 50, body: "Selected Clip/Image\\nor Staged Input Dir" },
    { id: "ontology", title: "2. Ontology Prompts", color: "#7c3aed", x: 24, y: 195, body: "person, cricket_bat,\\nleg_pad, cricket_ball, stumps" },
    { id: "detectors", title: "3. Multi-Detector Ensemble", color: "#059669", x: 295, y: 115, body: "YOLOE + Grounding DINO\\n+ OWLv2 Proposals" },
    { id: "consensus", title: "4. WBF + SAM 3 Verify", color: "#d97706", x: 575, y: 115, body: "Area Filter + Mask IoU\\nTighten & Geometric Check" },
    { id: "export", title: "5. Filtered Output", color: "#dc2626", x: 845, y: 115, body: "Class/Frame Filter\\nParquet + Preview Gallery" }
  ];

  const edges = [
    ["media", "detectors"],
    ["ontology", "detectors"],
    ["detectors", "consensus"],
    ["consensus", "export"]
  ];

  function drawWires() {
    svg.innerHTML = "";
    edges.forEach(([a, b]) => {
      const na = nodes.find(n => n.id === a);
      const nb = nodes.find(n => n.id === b);
      const x1 = na.x + 210, y1 = na.y + 44;
      const x2 = nb.x, y2 = nb.y + 44;
      const dx = Math.max(50, (x2 - x1) * 0.5);
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`);
      path.setAttribute("stroke", "#64748b");
      path.setAttribute("stroke-width", "2.5");
      path.setAttribute("fill", "none");
      svg.appendChild(path);
    });
  }

  nodes.forEach(n => {
    const card = document.createElement("div");
    card.style.cssText = `position:absolute;left:${n.x}px;top:${n.y}px;width:210px;background:#1e222b;border:1px solid #374151;border-radius:8px;box-shadow:0 6px 18px rgba(0,0,0,0.45);color:#f1f5f9;cursor:grab;`;
    card.innerHTML = `
      <div style="background:${n.color};padding:6px 10px;border-radius:7px 7px 0 0;font-weight:600;font-size:12px;display:flex;justify-content:space-between;align-items:center;">
        <span>${n.title}</span>
        <span style="width:8px;height:8px;border-radius:50%;background:#e2e8f0;display:inline-block;"></span>
      </div>
      <div style="padding:8px 10px;font-size:11px;color:#cbd5e1;white-space:pre-line;line-height:1.45;">${n.body}</div>
    `;
    let dragging = false, ox = 0, oy = 0;
    card.addEventListener("mousedown", e => {
      dragging = true;
      ox = e.clientX - n.x;
      oy = e.clientY - n.y;
      card.style.cursor = "grabbing";
    });
    window.addEventListener("mousemove", e => {
      if (!dragging) return;
      n.x = Math.max(8, Math.min(wrap.clientWidth - 220, e.clientX - ox));
      n.y = Math.max(8, Math.min(wrap.clientHeight - 95, e.clientY - oy));
      card.style.left = n.x + "px";
      card.style.top = n.y + "px";
      drawWires();
    });
    window.addEventListener("mouseup", () => {
      dragging = false;
      card.style.cursor = "grab";
    });
    layer.appendChild(card);
  });

  drawWires();
}
"""

configs = list_configs()
default_cfg = "configs/cricket_test.yaml" if "configs/cricket_test.yaml" in configs else configs[0]
specific_inputs = list_specific_inputs()

with gr.Blocks(title="Autolabel Pro — ComfyNode Studio") as demo:
    gr.Markdown("## Autolabel Pro — Specific Input & Output Workflow")

    with gr.Row():
        cfg_dropdown = gr.Dropdown(choices=configs, value=default_cfg, label="Active Workflow YAML")
        video_fps = gr.Slider(1.0, 30.0, value=5.0, step=1.0, label="Video FPS")
        max_images = gr.Slider(10, 200, value=100, step=10, label="Max Preview")
        min_score = gr.Slider(0.05, 0.90, value=0.20, step=0.05, label="Min Score Filter")
        clear_old_previews = gr.Checkbox(value=True, label="Clear Old Previews Before Run")
        queue_btn = gr.Button("Queue Prompt (Run + Preview)", variant="primary")

    gr.HTML(COMFY_CANVAS_HTML)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Node 1: Specific Input")
            specific_input_dd = gr.Dropdown(
                choices=specific_inputs,
                value=specific_inputs[0],
                label="Pick File From data/raw_images",
            )
            upload_specific_files = gr.File(
                label="Or Upload Specific Video/Image",
                file_count="multiple",
            )
            stage_input_btn = gr.Button("Use Selected / Uploaded Input")
            input_dir_box = gr.Textbox(value="./data/raw_images", label="Active project.input_dir")
            stage_status = gr.Textbox(label="Input Status", interactive=False)

        with gr.Column(scale=1):
            gr.Markdown("### Node 2: Ontology & Prompts")
            ontology_box = gr.Textbox(
                label="Class -> Final: prompt1, prompt2",
                lines=7,
                placeholder="cricket_bat -> cricket_bat: cricket bat, wooden bat, willow bat",
            )
            save_node_btn = gr.Button("Save All Node Parameters to YAML")
            save_status = gr.Textbox(label="YAML Sync Status", interactive=False)

        with gr.Column(scale=1):
            gr.Markdown("### Nodes 3, 4 & 5: Ensemble, SAM 3 & Tiering")
            with gr.Row():
                yoloe_on = gr.Checkbox(value=True, label="YOLOE")
                yoloe_conf = gr.Slider(0.05, 0.80, value=0.15, step=0.05, label="YOLOE Conf")
            with gr.Row():
                gdino_on = gr.Checkbox(value=True, label="Grounding DINO")
                gdino_box = gr.Slider(0.05, 0.80, value=0.20, step=0.05, label="DINO Box Thr")
            with gr.Row():
                owl_on = gr.Checkbox(value=True, label="OWLv2")
                owl_conf = gr.Slider(0.05, 0.80, value=0.15, step=0.05, label="OWLv2 Conf")
            min_area = gr.Number(value=0.0001, label="Min Box Area Ratio")
            min_agree = gr.Slider(1, 3, value=2, step=1, label="Min Models Agree")
            with gr.Row():
                sam3_on = gr.Checkbox(value=True, label="SAM 3 Verifier")
                sam3_iou = gr.Slider(0.10, 0.95, value=0.65, step=0.05, label="SAM 3 Min Mask IoU")
            auto_accept = gr.Slider(0.05, 0.90, value=0.28, step=0.02, label="Tiering Auto-Accept Score")

    with gr.Row():
        log_box = gr.Textbox(label="Execution Console", lines=10, max_lines=18)

    gr.Markdown("### Specific Output Filter & Frame Inspector")
    with gr.Row():
        class_filter_dd = gr.Dropdown(
            choices=["all", "cricket_bat", "leg_pad", "cricket_ball", "stumps", "person"],
            value="all",
            label="Filter Previews by Class",
        )
        name_filter_tb = gr.Textbox(
            value="",
            label="Filter Previews by Filename / Frame (e.g. f000048 or images)",
        )
        apply_filter_btn = gr.Button("Apply Output Filter")

    with gr.Row():
        with gr.Column(scale=2):
            gallery = gr.Gallery(
                label="Filtered Preview Images (Click an image to inspect)",
                columns=3,
                height="auto",
            )
        with gr.Column(scale=1):
            output_details_box = gr.Textbox(
                label="Selected Output & Detection Details",
                lines=18,
                interactive=False,
            )

    state_outputs = [
        input_dir_box,
        ontology_box,
        yoloe_on,
        yoloe_conf,
        gdino_on,
        gdino_box,
        owl_on,
        owl_conf,
        min_area,
        min_agree,
        sam3_on,
        sam3_iou,
        auto_accept,
        gallery,
        output_details_box,
    ]
    node_inputs = [
        cfg_dropdown,
        input_dir_box,
        ontology_box,
        yoloe_on,
        yoloe_conf,
        gdino_on,
        gdino_box,
        owl_on,
        owl_conf,
        min_area,
        min_agree,
        sam3_on,
        sam3_iou,
        auto_accept,
    ]

    demo.load(fn=load_state_from_yaml, inputs=cfg_dropdown, outputs=state_outputs)
    demo.load(fn=None, js=COMFY_JS)
    cfg_dropdown.change(fn=load_state_from_yaml, inputs=cfg_dropdown, outputs=state_outputs)

    stage_input_btn.click(
        fn=prepare_specific_input,
        inputs=[specific_input_dd, upload_specific_files],
        outputs=[input_dir_box, stage_status],
    )
    save_node_btn.click(fn=save_nodes_to_yaml, inputs=node_inputs, outputs=save_status)

    queue_btn.click(
        fn=queue_prompt,
        inputs=[
            cfg_dropdown,
            input_dir_box,
            video_fps,
            max_images,
            min_score,
            class_filter_dd,
            name_filter_tb,
            clear_old_previews,
        ]
        + node_inputs[2:],
        outputs=[log_box, gallery, output_details_box],
    )

    apply_filter_btn.click(
        fn=apply_output_filter_ui,
        inputs=[cfg_dropdown, class_filter_dd, name_filter_tb, min_score],
        outputs=[gallery, output_details_box],
    )

    gallery.select(
        fn=on_gallery_select,
        inputs=[cfg_dropdown, class_filter_dd],
        outputs=output_details_box,
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True, theme=gr.themes.Base(primary_hue="emerald", neutral_hue="slate"))
