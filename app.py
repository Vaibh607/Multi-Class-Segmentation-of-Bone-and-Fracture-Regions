"""
Interactive Gradio Demo for FracAtlas Bone & Fracture Segmentation.

Run locally:
    python app.py

Deploy to Hugging Face Spaces:
    Upload app.py, attention_unet.py, predict.py, hierarchical_multiclass.py,
    requirements.txt, samples/inputs/, and checkpoints/*.pth.
"""

import os
import time
import cv2
import numpy as np
import torch
import gradio as gr

from predict import MODE_DEFAULTS, preprocess_image, load_unet, build_overlay

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_MODEL_CACHE: dict[tuple[str, int], torch.nn.Module] = {}
_FLEXRAY_CACHE = None

MODE_LABELS = {
    "Stage 4: Boundary-Aware 3-Class Attention U-Net (512x512)": "3class_boundary",
    "Stage 2: High-Recall 3-Class Attention U-Net (256x256)": "3class_attention",
    "Binary Boundary-Aware Attention U-Net (512x512)": "binary_boundary",
    "Stage 5: Hierarchical Cascade (FleXray Bone Gate + Boundary 512)": "cascade",
}


def get_cached_model(mode: str):
    cfg = MODE_DEFAULTS[mode]
    key = (cfg["checkpoint"], cfg["out_channels"])
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = load_unet(cfg["checkpoint"], cfg["out_channels"], DEVICE)
    return _MODEL_CACHE[key], cfg


def get_cached_flexray():
    global _FLEXRAY_CACHE
    if _FLEXRAY_CACHE is None:
        from fxr.inference import FleXraySegmenter

        _FLEXRAY_CACHE = FleXraySegmenter.from_pretrained(device=DEVICE)
    return _FLEXRAY_CACHE


def build_heatmap(prob_map: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Convert a [0, 1] fracture probability map into an RGB Inferno heatmap."""
    h, w = target_hw
    prob_native = cv2.resize(prob_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    prob_u8 = np.clip(prob_native * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)


def run_segmentation(image_rgb: np.ndarray, mode_label: str, threshold: float):
    if image_rgb is None:
        raise gr.Error("Please upload an X-ray image or click one of the sample scans below.")

    mode = MODE_LABELS[mode_label]
    try:
        model, cfg = get_cached_model(mode)
    except FileNotFoundError as exc:
        raise gr.Error(str(exc)) from exc

    raw_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    img_gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    h_orig, w_orig = img_gray.shape

    enhanced_gray, input_tensor = preprocess_image(img_gray, cfg["img_size"])
    input_tensor = input_tensor.to(DEVICE)

    t0 = time.time()
    with torch.no_grad():
        logits = model(input_tensor)
        if cfg["out_channels"] == 3:
            probs_all = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            pred_mask = np.argmax(probs_all, axis=0).astype(np.uint8)
            frac_prob = probs_all[2]
        else:
            frac_prob = torch.sigmoid(logits).squeeze().cpu().numpy()
            frac_bin = (frac_prob >= threshold).astype(np.uint8)

            if mode == "cascade":
                from hierarchical_multiclass import unpad_and_resize_single_mask

                flexray = get_cached_flexray()
                non_bone = {"background", "kidneys", "liver", "spleen", "lungs", "heart"}
                bone_indices = [i for i, l in enumerate(flexray.label_names) if l not in non_bone]

                # FleXray expects an image path or PIL/array; save temp buffer safely if needed
                tmp_path = os.path.join("results", "_gradio_tmp_input.png")
                os.makedirs("results", exist_ok=True)
                cv2.imwrite(tmp_path, raw_bgr)
                flex_pred = flexray.predict(tmp_path, threshold=0.5)
                masks_256 = flex_pred.masks[0].cpu().numpy()
                bone_bin_256 = (np.sum(masks_256[bone_indices], axis=0) > 0).astype(np.uint8)
                bone_native = unpad_and_resize_single_mask(bone_bin_256, (h_orig, w_orig))

                frac_native = cv2.resize(frac_bin, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
                frac_gated = frac_native & bone_native

                pred_mask = np.zeros_like(bone_native, dtype=np.uint8)
                pred_mask[bone_native > 0] = 1
                pred_mask[frac_gated > 0] = 2
            else:
                pred_mask = np.where(frac_bin > 0, 2, 0).astype(np.uint8)

    elapsed_ms = (time.time() - t0) * 1000.0

    _, overlay_bgr = build_overlay(raw_bgr, pred_mask)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    heatmap_rgb = build_heatmap(frac_prob, (h_orig, w_orig))

    total_px = pred_mask.size
    bone_pct = 100.0 * np.sum(pred_mask == 1) / total_px
    frac_pct = 100.0 * np.sum(pred_mask == 2) / total_px

    summary_md = (
        f"### Inference Summary\n"
        f"- **Pipeline Mode:** `{mode}` (`{cfg['img_size']}x{cfg['img_size']}`)\n"
        f"- **Device:** `{DEVICE.upper()}` | **Latency:** `{elapsed_ms:.1f} ms`\n"
        f"- **Intact Bone Area (Cyan):** `{bone_pct:.2f}%`\n"
        f"- **Predicted Fracture Area (Red):** `{frac_pct:.3f}%`"
    )

    return enhanced_gray, overlay_rgb, heatmap_rgb, summary_md


SAMPLE_PATHS = [
    [os.path.join("samples", "inputs", name)]
    for name in ["IMG0003298.jpg", "IMG0003374.jpg", "IMG0003397.jpg", "IMG0003653.jpg"]
    if os.path.exists(os.path.join("samples", "inputs", name))
]

with gr.Blocks(title="FracAtlas Bone & Fracture Segmentation") as demo:
    gr.Markdown(
        "# Multi-Class Bone & Fracture Segmentation in Musculoskeletal X-Rays\n"
        "Upload a musculoskeletal radiograph or click a sample scan below to run **CLAHE enhancement**, "
        "**Attention U-Net / Boundary SDM**, and **FleXray anatomical prior gating**. "
        "(*Cyan = Intact Bone, Red = Fracture*)"
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(type="numpy", label="Input X-Ray Radiograph")
            mode_dd = gr.Dropdown(
                choices=list(MODE_LABELS.keys()),
                value="Stage 4: Boundary-Aware 3-Class Attention U-Net (512x512)",
                label="Segmentation Model / Stage",
            )
            thresh_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.5,
                step=0.05,
                label="Fracture Threshold (Binary & Cascade Modes)",
            )
            run_btn = gr.Button("Run Segmentation", variant="primary")
            metrics_out = gr.Markdown(label="Metrics")

        with gr.Column(scale=2):
            with gr.Row():
                clahe_out = gr.Image(type="numpy", label="CLAHE Enhanced Input")
                overlay_out = gr.Image(type="numpy", label="Clinical Overlay (Cyan: Bone | Red: Fracture)")
            heatmap_out = gr.Image(type="numpy", label="Fracture Probability Heatmap")

    if SAMPLE_PATHS:
        gr.Examples(
            examples=SAMPLE_PATHS,
            inputs=[input_img],
            label="Sample FracAtlas Test Radiographs (Click to Load)",
        )

    run_btn.click(
        fn=run_segmentation,
        inputs=[input_img, mode_dd, thresh_slider],
        outputs=[clahe_out, overlay_out, heatmap_out, metrics_out],
    )


if __name__ == "__main__":
    demo.launch()
