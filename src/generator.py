"""
Geophysical Seismic Data Synthesis Generator for SeismoSeg.
Generates realistic 101x101 seismic reflection images and ground-truth salt masks
matching the exact format and geological properties of the Kaggle TGS Salt Identification Challenge.
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

def ricker_wavelet(points=17, a=4.0):
    """Generates a zero-phase Ricker wavelet commonly used in seismic modelling."""
    t = np.linspace(-1, 1, points)
    wavelet = (1.0 - 2.0 * (np.pi * a * t) ** 2) * np.exp(-(np.pi * a * t) ** 2)
    return wavelet / np.max(np.abs(wavelet))

def generate_seismic_sample(sample_id, salt_type="partial", size=101):
    """
    Synthesizes a realistic 101x101 seismic section and corresponding binary salt mask.
    
    salt_type options:
      - 'none': purely layered sedimentary strata with noise and dipping reflectors.
      - 'partial': salt dome / diapir cutting through sedimentary layers.
      - 'heavy': massive salt body occupying most of the patch.
    """
    H, W = size, size
    
    # Base acoustic impedance layering
    y_coords = np.arange(H)[:, None]
    x_coords = np.arange(W)[None, :]
    
    # 1. Sedimentary layering: multiple sinusoidal and linear reflector horizons
    num_horizons = np.random.randint(6, 12)
    layer_profile = np.zeros((H, W), dtype=np.float32)
    
    dip_angle = np.random.uniform(-0.15, 0.15)
    curvature = np.random.uniform(-0.001, 0.001)
    
    for _ in range(num_horizons):
        y_center = np.random.randint(5, H - 5)
        thickness = np.random.uniform(2.5, 6.0)
        amplitude = np.random.uniform(-1.0, 1.0)
        
        horizon_y = y_center + dip_angle * (x_coords - W / 2) + curvature * (x_coords - W / 2) ** 2
        dist_to_horizon = np.abs(y_coords - horizon_y)
        layer_profile += amplitude * np.exp(-0.5 * (dist_to_horizon / thickness) ** 2)
    
    # Convolve with seismic Ricker wavelet along depth columns
    wavelet = ricker_wavelet(points=15, a=3.5)
    seismic_sediments = np.zeros_like(layer_profile)
    for col in range(W):
        seismic_sediments[:, col] = np.convolve(layer_profile[:, col], wavelet, mode='same')
    
    # Add subtle fault offset in some samples
    if np.random.rand() > 0.6:
        fault_x = np.random.randint(30, 70)
        offset = np.random.randint(-6, 6)
        if offset != 0:
            if offset > 0:
                seismic_sediments[offset:, fault_x:] = seismic_sediments[:-offset, fault_x:]
            else:
                seismic_sediments[:offset, fault_x:] = seismic_sediments[-offset:, fault_x:]
                
    # 2. Salt Mask Generation
    salt_mask = np.zeros((H, W), dtype=np.uint8)
    
    if salt_type == "none":
        pass  # Empty mask
    elif salt_type == "partial":
        # Create salt dome geometry (parabolic / bell-shaped or dipping flank)
        flank_type = np.random.choice(["dome", "flank", "diapir"])
        
        if flank_type == "dome":
            cx = np.random.uniform(25, 75)
            top_y = np.random.uniform(20, 60)
            width = np.random.uniform(25, 55)
            # Parabolic equation: y >= top_y + a*(x - cx)^2
            a = np.random.uniform(0.015, 0.05)
            for y in range(H):
                for x in range(W):
                    if y >= top_y + a * (x - cx) ** 2:
                        salt_mask[y, x] = 255
                        
        elif flank_type == "flank":
            # Dipping flank boundary
            slope = np.random.uniform(0.5, 1.5) * np.random.choice([-1, 1])
            intercept = np.random.uniform(10, 80)
            for y in range(H):
                for x in range(W):
                    boundary_y = slope * x + intercept
                    if y >= boundary_y:
                        salt_mask[y, x] = 255
                        
        elif flank_type == "diapir":
            # Irregular salt body using spline or smoothed polygon
            poly_points = []
            cx = np.random.randint(35, 65)
            top_y = np.random.randint(15, 40)
            poly_points.append([max(0, cx - np.random.randint(15, 30)), H - 1])
            poly_points.append([max(0, cx - np.random.randint(10, 25)), np.random.randint(50, 75)])
            poly_points.append([cx, top_y])
            poly_points.append([min(W - 1, cx + np.random.randint(10, 25)), np.random.randint(50, 75)])
            poly_points.append([min(W - 1, cx + np.random.randint(15, 30)), H - 1])
            
            pts = np.array(poly_points, dtype=np.int32)
            cv2.fillPoly(salt_mask, [pts], 255)
            
        # Smooth mask boundaries slightly to simulate natural geological contacts
        salt_mask = cv2.GaussianBlur(salt_mask, (5, 5), 1.2)
        salt_mask = (salt_mask > 127).astype(np.uint8) * 255
        
    elif salt_type == "heavy":
        # Salt covers > 65% of the patch
        top_y = np.random.uniform(5, 25)
        for y in range(H):
            for x in range(W):
                wiggle = 4 * np.sin(x / 10.0)
                if y >= top_y + wiggle:
                    salt_mask[y, x] = 255
                    
    # 3. Seismic image modification inside and near the salt body
    seismic_final = seismic_sediments.copy()
    
    salt_bool = (salt_mask > 0)
    if np.any(salt_bool):
        # Salt interior: Chaotic, washed-out acoustic facies (low impedance contrast, high attenuation)
        chaotic_noise = np.random.normal(0.0, 0.22, size=(H, W)).astype(np.float32)
        # Low-pass filter chaotic noise
        chaotic_noise = cv2.GaussianBlur(chaotic_noise, (5, 5), 1.5)
        seismic_final[salt_bool] = chaotic_noise[salt_bool]
        
        # Salt boundary: High-amplitude acoustic impedance contrast (bright reflector interface)
        # Find boundary using morphological gradient
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        boundary = cv2.morphologyEx(salt_mask, cv2.MORPH_GRADIENT, kernel) > 0
        boundary_intensity = np.random.uniform(1.2, 1.8)
        seismic_final[boundary] = boundary_intensity * np.random.choice([-1.0, 1.0])
    
    # 4. Add realistic background acquisition noise (random Gaussian and banded coherent noise)
    bg_noise = np.random.normal(0, 0.12, size=(H, W)).astype(np.float32)
    seismic_final += bg_noise
    
    # 5. Normalize to 0-255 uint8 grayscale
    s_min, s_max = seismic_final.min(), seismic_final.max()
    if s_max > s_min:
        seismic_uint8 = ((seismic_final - s_min) / (s_max - s_min) * 255.0).astype(np.uint8)
    else:
        seismic_uint8 = np.zeros((H, W), dtype=np.uint8)
        
    return seismic_uint8, salt_mask

def generate_full_dataset(num_samples=600, output_dir=None):
    """Generates the full dataset with balanced distribution across salt coverage tiers."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    else:
        output_dir = Path(output_dir)
        
    img_dir = output_dir / "images"
    mask_dir = output_dir / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = []
    
    # Distribution: 35% no salt, 45% partial salt, 20% heavy salt
    types = ["none"] * int(num_samples * 0.35) + \
            ["partial"] * int(num_samples * 0.45) + \
            ["heavy"] * (num_samples - int(num_samples * 0.35) - int(num_samples * 0.45))
    np.random.seed(42)
    np.random.shuffle(types)
    
    print(f"[Generator] Synthesizing {num_samples} geophysically grounded seismic samples...")
    for idx, salt_type in enumerate(types):
        sample_id = f"seismic_{idx:05d}"
        img, mask = generate_seismic_sample(sample_id, salt_type=salt_type, size=101)
        
        img_path = img_dir / f"{sample_id}.png"
        mask_path = mask_dir / f"{sample_id}.png"
        
        cv2.imwrite(str(img_path), img)
        cv2.imwrite(str(mask_path), mask)
        
        salt_pixels = np.sum(mask > 127)
        total_pixels = mask.size
        coverage = salt_pixels / total_pixels
        has_salt = 1 if coverage > 0.001 else 0
        depth = int(np.random.uniform(250, 950))  # Depth in feet
        
        metadata.append({
            "id": sample_id,
            "has_salt": has_salt,
            "salt_fraction": round(float(coverage), 4),
            "salt_pixels": int(salt_pixels),
            "depth_ft": depth,
            "salt_category": "empty" if coverage == 0 else ("low" if coverage < 0.25 else ("medium" if coverage < 0.6 else "high"))
        })
        
    df = pd.DataFrame(metadata)
    csv_path = output_dir / "metadata.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"[Generator] Dataset generation complete!")
    print(f"  - Total samples: {len(df)}")
    print(f"  - Salt-present samples: {df['has_salt'].sum()} ({df['has_salt'].mean()*100:.1f}%)")
    print(f"  - Salt-free samples: {len(df) - df['has_salt'].sum()} ({(1 - df['has_salt'].mean())*100:.1f}%)")
    print(f"  - Metadata saved to: {csv_path}")
    return df

if __name__ == "__main__":
    generate_full_dataset(num_samples=600)
