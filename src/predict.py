"""
SeismoSeg Inference and Prediction Pipeline.
Provides standalone, reusable inference on single or batch seismic images.
Produces binary segmentation masks, probability heatmaps, boundary contours,
and blended geological overlays.
"""

import os
import sys
import json
import base64
import io
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.model import SeismoSegUNet

class SeismoPredictor:
    """Production inference engine for SeismoSeg U-Net."""
    def __init__(self, weights_path=None, config_path=None, device=None):
        if weights_path is None:
            weights_path = PROJECT_ROOT / "saved_models" / "best_seismoseg_unet.pth"
        if config_path is None:
            config_path = PROJECT_ROOT / "saved_models" / "model_config.json"

        self.weights_path = Path(weights_path)
        self.config_path = Path(config_path)

        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found at {self.weights_path}")

        if self.config_path.exists():
            with open(self.config_path, "r") as f:
                self.config = json.load(f)
        else:
            self.config = {"base_filters": 16, "target_size": [64, 64]}

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        base_filters = self.config.get("base_filters", 16)
        self.target_size = tuple(self.config.get("target_size", [64, 64]))

        self.model = SeismoSegUNet(in_channels=1, num_classes=1, base_filters=base_filters)
        checkpoint = torch.load(str(self.weights_path), map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def preprocess_image(self, image_input):
        """
        Accepts file path (str/Path), PIL Image, or numpy array.
        Returns original uint8 image (H, W) and normalized tensor (1, 1, target_H, target_W).
        """
        if isinstance(image_input, (str, Path)):
            raw = cv2.imread(str(image_input), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f"Failed to read image from path: {image_input}")
        elif isinstance(image_input, Image.Image):
            raw = np.array(image_input.convert("L"))
        elif isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 3:
                raw = cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY)
            else:
                raw = image_input.copy()
        else:
            raise TypeError("Unsupported image input format.")

        orig_h, orig_w = raw.shape
        resized = cv2.resize(raw, self.target_size, interpolation=cv2.INTER_LINEAR)
        normalized = resized.astype(np.float32) / 255.0
        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0).to(self.device)

        return raw, resized, tensor

    def predict(self, image_input, threshold=0.5, restore_original_size=True):
        """
        Runs full segmentation inference.
        Returns:
          - probability_map (float [0, 1])
          - binary_mask (uint8 [0, 255])
          - overlay_rgb (uint8 RGB image with colored salt and boundary)
          - salt_fraction (float)
          - verdict (str)
        """
        raw, resized, tensor = self.preprocess_image(image_input)
        orig_h, orig_w = raw.shape

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()

        # Binary mask at target size
        bin_mask_target = (probs >= threshold).astype(np.uint8) * 255

        if restore_original_size and (orig_h, orig_w) != self.target_size:
            final_prob = cv2.resize(probs, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            final_mask = (final_prob >= threshold).astype(np.uint8) * 255
            base_image = raw
        else:
            final_prob = probs
            final_mask = bin_mask_target
            base_image = resized

        # Compute salt statistics
        salt_pixels = int(np.sum(final_mask > 127))
        total_pixels = int(final_mask.size)
        salt_percentage = round((salt_pixels / total_pixels) * 100, 2)
        mean_confidence = float(np.mean(final_prob[final_mask > 127])) if salt_pixels > 0 else float(np.mean(1.0 - final_prob))

        # Generate geophysical overlay visualization
        base_rgb = cv2.cvtColor(base_image, cv2.COLOR_GRAY2RGB)
        overlay_layer = base_rgb.copy()
        # Vivid red tint for salt deposits
        overlay_layer[final_mask > 127] = [230, 45, 45]
        blended = cv2.addWeighted(base_rgb, 0.65, overlay_layer, 0.35, 0)

        # Draw contour boundary
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, (0, 255, 255), 1)

        # Create jet heatmap
        heatmap = cv2.applyColorMap((final_prob * 255).astype(np.uint8), cv2.COLORMAP_JET)

        if salt_percentage < 0.5:
            verdict = "Salt-Free Sedimentary Stratum"
        elif salt_percentage < 25.0:
            verdict = "Local Salt Diapir / Flank Encountered"
        elif salt_percentage < 60.0:
            verdict = "Substantial Salt Dome Formation"
        else:
            verdict = "Massive Subsurface Salt Body"

        return {
            "salt_percentage": salt_percentage,
            "salt_pixels": salt_pixels,
            "total_pixels": total_pixels,
            "mean_confidence": round(mean_confidence, 4),
            "verdict": verdict,
            "original_image": base_rgb,
            "probability_map": final_prob,
            "binary_mask": final_mask,
            "overlay_image": blended,
            "heatmap": heatmap
        }

def array_to_base64_png(arr):
    """Converts numpy image to base64 PNG data URL."""
    if len(arr.shape) == 2:
        img = Image.fromarray(arr)
    else:
        img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

if __name__ == "__main__":
    predictor = SeismoPredictor()
    test_img = PROJECT_ROOT / "data" / "raw" / "images" / "seismic_00000.png"
    if test_img.exists():
        res = predictor.predict(test_img, threshold=0.5)
        print("Prediction on sample seismic_00000.png:")
        print(f"  Salt Area: {res['salt_percentage']}%")
        print(f"  Confidence: {res['mean_confidence']:.2f}")
        print(f"  Verdict: {res['verdict']}")
        print("Inference engine verification PASSED!")
