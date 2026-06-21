from __future__ import annotations
import cv2
import numpy as np


def dark_channel(image_rgb: np.ndarray, window_size: int = 15) -> np.ndarray:
    min_channel = np.min(image_rgb, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window_size, window_size))
    return cv2.erode(min_channel, kernel)

def estimate_atmospheric_light(image_rgb: np.ndarray, dark_channel: np.ndarray) -> np.ndarray:
    h, w = dark_channel.shape
    num_bright = max(int(h * w * 0.001), 1)

    flat_dark = dark_channel.reshape(-1)
    flat_img = image_rgb.reshape(-1, 3)
    indices = np.argpartition(flat_dark, -num_bright)[-num_bright:]

    candidates = flat_img[indices]
    brightness = np.sum(candidates, axis=1)
    atmospheric_light = candidates[np.argmax(brightness)]
    return atmospheric_light

def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 41, eps: float = 1e-3) -> np.ndarray:
    mean_g = cv2.boxFilter(guide, cv2.CV_32F, (radius, radius))
    mean_s = cv2.boxFilter(src, cv2.CV_32F, (radius, radius))
    corr_g = cv2.boxFilter(guide * guide, cv2.CV_32F, (radius, radius))
    corr_gs = cv2.boxFilter(guide * src, cv2.CV_32F, (radius, radius))

    var_g = corr_g - mean_g * mean_g
    cov_gs = corr_gs - mean_g * mean_s

    a = cov_gs / (var_g + eps)
    b = mean_s - a * mean_g

    mean_a = cv2.boxFilter(a, cv2.CV_32F, (radius, radius))
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (radius, radius))
    return mean_a * guide + mean_b

def estimate_transmission(image_rgb: np.ndarray, atmospheric_light: np.ndarray,
                          omega: float = 0.88,window_size: int = 15,) -> np.ndarray:
    normalized = image_rgb / (atmospheric_light.reshape(1, 1, 3) + 1e-6)
    dark = dark_channel(normalized, window_size=window_size)
    transmission = 1.0 - omega * dark
    return np.clip(transmission, 0.0, 1.0)

def dehaze_restoration(image_bgr: np.ndarray) -> np.ndarray:
    #1 - BGR to RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    #2 - Usage of helpers
    dark = dark_channel(image_rgb, window_size=15)
    atmospheric_light = estimate_atmospheric_light(image_rgb, dark)
    transmission = estimate_transmission(image_rgb, atmospheric_light, omega=0.88, window_size=15)

    gray_guide = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    transmission = guided_filter(gray_guide, transmission.astype(np.float32), radius=41, eps=1e-3)

    #3 - Conservative floor to avoid noise amplification in very dense fog.
    transmission = np.clip(transmission, 0.30, 0.95)

    #4 - Recovering haze free image
    recovered = (image_rgb - atmospheric_light.reshape(1, 1, 3)) / transmission[:, :, None] + atmospheric_light.reshape(1, 1, 3)
    recovered = np.clip(recovered, 0, 1)
    recovered_bgr = cv2.cvtColor((recovered * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    #5 - Mild contrast recovery
    lab = cv2.cvtColor(recovered_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    l_final = cv2.addWeighted(l, 0.60, l2, 0.40, 0)
    refined = cv2.cvtColor(cv2.merge([l_final, a, b]), cv2.COLOR_LAB2BGR)

    #6 - Blend with original image
    natural = cv2.addWeighted(image_bgr, 0.25, refined, 0.75, 0)

    return natural

def transmission_to_bgr(transmission: np.ndarray) -> np.ndarray:
    transmission_u8 = np.clip(transmission * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(transmission_u8, cv2.COLOR_GRAY2BGR)


def atmospheric_light_patch(atmospheric_light: np.ndarray, shape) -> np.ndarray:
    patch_rgb = np.ones(shape, dtype=np.float32)
    patch_rgb[:] = atmospheric_light.reshape(1, 1, 3)
    return cv2.cvtColor((patch_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def get_restoration_steps(image_bgr: np.ndarray):
    steps = []

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    dark = dark_channel(image_rgb, window_size=15)
    steps.append(("Dark Channel", transmission_to_bgr(dark)))

    atmospheric_light = estimate_atmospheric_light(image_rgb, dark)
    steps.append(("Atmospheric Light", atmospheric_light_patch(atmospheric_light, image_bgr.shape)))

    transmission = estimate_transmission(image_rgb, atmospheric_light, omega=0.88, window_size=15)
    steps.append(("Raw Transmission", transmission_to_bgr(transmission)))

    gray_guide = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    transmission_refined = guided_filter(gray_guide, transmission.astype(np.float32), radius=41, eps=1e-3)
    steps.append(("Guided Transmission", transmission_to_bgr(np.clip(transmission_refined, 0, 1))))

    transmission_clipped = np.clip(transmission_refined, 0.30, 0.95)

    recovered = (image_rgb - atmospheric_light.reshape(1, 1, 3)) / transmission_clipped[:, :, None] + atmospheric_light.reshape(1, 1, 3)
    recovered = np.clip(recovered, 0, 1)
    recovered_bgr = cv2.cvtColor((recovered * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    steps.append(("Recovered Image", recovered_bgr))

    lab = cv2.cvtColor(recovered_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    l_final = cv2.addWeighted(l, 0.60, l2, 0.40, 0)
    refined = cv2.cvtColor(cv2.merge([l_final, a, b]), cv2.COLOR_LAB2BGR)
    steps.append(("Contrast Recovery", refined))

    natural = cv2.addWeighted(image_bgr, 0.25, refined, 0.75, 0)
    steps.append(("Restoration Final", natural))

    return steps