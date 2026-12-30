"""
Single-Image Inference CLI for FracAtlas Bone & Fracture Segmentation.

Supports:
  - 3class_attention : Stage 2 3-Class Attention U-Net (256x256, highest Recall/DSC)
  - 3class_boundary  : Stage 4 Boundary-Aware 3-Class Attention U-Net (512x512, best HD95)
  - binary_boundary  : Binary Boundary-Aware Attention U-Net (512x512)
  - cascade          : Stage 5 Hierarchical Cascade (FleXray Bone Prior + Binary Boundary U-Net 512)

Example:
  python predict.py --image samples/inputs/IMG0003298.jpg --mode 3class_boundary --out prediction.png
"""

import os
import time
import argparse
import cv2
import numpy as np
import torch

from attention_unet import AttentionUNet


MODE_DEFAULTS = {
    "3class_attention": {
        "checkpoint": "checkpoints/best_3class_attention_unet.pth",
        "img_size": 256,
        "out_channels": 3,
    },
    "3class_boundary": {
        "checkpoint": "checkpoints/best_3class_boundary_unet_512.pth",
        "img_size": 512,
        "out_channels": 3,
    },
    "binary_boundary": {
        "checkpoint": "checkpoints/best_boundary_unet_512.pth",
        "img_size": 512,
        "out_channels": 1,
    },
    "cascade": {
        "checkpoint": "checkpoints/best_boundary_unet_512.pth",
        "img_size": 512,
        "out_channels": 1,
    },
}


def preprocess_image(img_gray: np.ndarray, img_size: int) -> tuple[np.ndarray, torch.Tensor]:
    """Apply CLAHE contrast enhancement, resize, and convert to [1, 1, H, W] tensor."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_gray)
    resized = cv2.resize(enhanced, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    return enhanced, tensor


def load_unet(checkpoint_path: str, out_channels: int, device: str) -> AttentionUNet:
    """Load AttentionUNet weights from a checkpoint file."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Place trained weights in checkpoints/ or pass --checkpoint."
        )
    model = AttentionUNet(in_channels=1, out_channels=out_channels, base_features=32).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def build_overlay(raw_bgr: np.ndarray, pred_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Create colorized segmentation map and clinical overlay:
      - Class 0 (Background): Black / transparent
      - Class 1 (Intact Bone): Cyan (BGR: 255, 220, 0)
      - Class 2 (Fracture):    Red  (BGR: 0, 0, 255)
    """
    h, w = raw_bgr.shape[:2]
    mask_native = cv2.resize(pred_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

    color_map = np.zeros_like(raw_bgr)
    color_map[mask_native == 1] = (255, 220, 0)  # Cyan for bone
    color_map[mask_native == 2] = (0, 0, 255)    # Red for fracture

    overlay = raw_bgr.copy()
    bone_idx = mask_native == 1
    frac_idx = mask_native == 2
    overlay[bone_idx] = cv2.addWeighted(raw_bgr[bone_idx], 0.65, color_map[bone_idx], 0.35, 0)
    overlay[frac_idx] = cv2.addWeighted(raw_bgr[frac_idx], 0.30, color_map[frac_idx], 0.70, 0)
    return color_map, overlay


def main():
    parser = argparse.ArgumentParser(description="Single-image inference for FracAtlas segmentation.")
    parser.add_argument("--image", required=True, help="Path to input musculoskeletal X-ray image.")
    parser.add_argument(
        "--mode",
        default="3class_boundary",
        choices=list(MODE_DEFAULTS.keys()),
        help="Model pipeline mode (default: 3class_boundary).",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional custom checkpoint path.")
    parser.add_argument("--img_size", type=int, default=None, help="Optional input resolution override.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Sigmoid threshold for binary/cascade modes.")
    parser.add_argument("--out", default="prediction_output.png", help="Output path for 4-panel diagnostic PNG.")
    args = parser.parse_args()

    cfg = MODE_DEFAULTS[args.mode]
    ckpt_path = args.checkpoint or cfg["checkpoint"]
    img_size = args.img_size or cfg["img_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    raw_bgr = cv2.imread(args.image)
    if raw_bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    img_gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    enhanced_gray, input_tensor = preprocess_image(img_gray, img_size)
    input_tensor = input_tensor.to(device)

    model = load_unet(ckpt_path, cfg["out_channels"], device)

    t0 = time.time()
    with torch.no_grad():
        logits = model(input_tensor)
        if cfg["out_channels"] == 3:
            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        else:
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()
            frac_bin = (probs >= args.threshold).astype(np.uint8)
            if args.mode == "cascade":
                from hierarchical_multiclass import unpad_and_resize_single_mask
                from fxr.inference import FleXraySegmenter

                flexray = FleXraySegmenter.from_pretrained(device=device)
                non_bone = {"background", "kidneys", "liver", "spleen", "lungs", "heart"}
                bone_indices = [i for i, l in enumerate(flexray.label_names) if l not in non_bone]
                flex_pred = flexray.predict(args.image, threshold=0.5)
                masks_256 = flex_pred.masks[0].cpu().numpy()
                bone_bin_256 = (np.sum(masks_256[bone_indices], axis=0) > 0).astype(np.uint8)
                bone_native = unpad_and_resize_single_mask(bone_bin_256, img_gray.shape)
                frac_native = cv2.resize(frac_bin, (img_gray.shape[1], img_gray.shape[0]), interpolation=cv2.INTER_NEAREST)
                frac_gated = frac_native & bone_native

                pred_mask = np.zeros_like(bone_native, dtype=np.uint8)
                pred_mask[bone_native > 0] = 1
                pred_mask[frac_gated > 0] = 2
            else:
                pred_mask = np.where(frac_bin > 0, 2, 0).astype(np.uint8)

    elapsed_ms = (time.time() - t0) * 1000.0

    # Build 4-panel diagnostic image: Raw | CLAHE | Color Mask | Overlay
    enhanced_bgr = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
    color_map, overlay = build_overlay(raw_bgr, pred_mask)

    panel_h = 480
    scale = panel_h / raw_bgr.shape[0]
    panel_w = int(raw_bgr.shape[1] * scale)
    panels = [
        cv2.resize(raw_bgr, (panel_w, panel_h)),
        cv2.resize(enhanced_bgr, (panel_w, panel_h)),
        cv2.resize(color_map, (panel_w, panel_h)),
        cv2.resize(overlay, (panel_w, panel_h)),
    ]
    labels = ["Raw X-Ray", "CLAHE Enhanced", "Predicted Classes", "Clinical Overlay"]
    for panel, label in zip(panels, labels):
        cv2.putText(panel, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    strip = np.hstack(panels)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, strip)

    total_px = pred_mask.size
    bone_pct = 100.0 * np.sum(pred_mask == 1) / total_px
    frac_pct = 100.0 * np.sum(pred_mask == 2) / total_px
    print(f"[Done] Mode={args.mode} | Device={device} | Latency={elapsed_ms:.1f} ms")
    print(f"       Bone Area={bone_pct:.2f}% | Fracture Area={frac_pct:.3f}%")
    print(f"       Saved diagnostic strip -> {args.out}")


if __name__ == "__main__":
    main()
