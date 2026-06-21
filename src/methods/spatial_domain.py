from __future__ import annotations
import cv2
import numpy as np


def white_balance(image_bgr: np.ndarray) -> np.ndarray:
    img = image_bgr.astype(np.float32) / 255.0
    channel_means = img.reshape(-1, 3).mean(axis=0) + 1e-6
    gray_mean = float(channel_means.mean())
    balanced = img * (gray_mean / channel_means)
    return np.clip(balanced, 0.0, 1.0)

def dehaze_spatial(image_bgr: np.ndarray) -> np.ndarray:
    #1 - White balancing
    wb = white_balance(image_bgr)

    #2 - BGR to HSV
    hsv = cv2.cvtColor((wb * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    #3 - Applying CLAHE on the V channel
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    v_enhanced = clahe.apply(v.astype(np.uint8)).astype(np.float32)

    #4 - Saturation incremention
    s_enhanced = np.clip(s * 1.05, 0, 255)

    enhanced_hsv = cv2.merge([
        h.astype(np.uint8),
        s_enhanced.astype(np.uint8),
        v_enhanced.astype(np.uint8),
    ])
    enhanced = cv2.cvtColor(enhanced_hsv, cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0

    #5 - Bilateral filtering
    filtered = cv2.bilateralFilter((enhanced * 255).astype(np.uint8), 5, 25, 25)
    filtered_f = filtered.astype(np.float32) / 255.0

    #6 - Mild unsharp masking
    blurred = cv2.GaussianBlur(filtered_f, (0, 0), 1.0)
    sharpened = np.clip(filtered_f * 1.05 + (filtered_f - blurred) * 0.35, 0, 1)

    #7 - Clipping the values
    final_output = np.clip(sharpened, 0, 1)

    return (final_output * 255).astype(np.uint8)

def get_spatial_steps(image_bgr: np.ndarray):
    steps = [("Input", image_bgr.copy())]

    wb = white_balance(image_bgr)
    steps.append(("White Balance", (wb * 255).astype(np.uint8)))

    hsv = cv2.cvtColor((wb * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    v_enhanced = clahe.apply(v.astype(np.uint8)).astype(np.float32)
    s_enhanced = np.clip(s * 1.05, 0, 255)

    enhanced_hsv = cv2.merge([
        h.astype(np.uint8),
        s_enhanced.astype(np.uint8),
        v_enhanced.astype(np.uint8),
    ])
    enhanced = cv2.cvtColor(enhanced_hsv, cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    steps.append(("CLAHE + Saturation", (enhanced * 255).astype(np.uint8)))

    filtered = cv2.bilateralFilter((enhanced * 255).astype(np.uint8), 5, 25, 25)
    filtered_f = filtered.astype(np.float32) / 255.0
    steps.append(("Bilateral Filter", filtered))

    blurred = cv2.GaussianBlur(filtered_f, (0, 0), 1.0)
    sharpened = np.clip(filtered_f * 1.05 + (filtered_f - blurred) * 0.35, 0, 1)
    final_output = np.clip(sharpened, 0, 1)
    steps.append(("Spatial Final", (final_output * 255).astype(np.uint8)))

    return steps