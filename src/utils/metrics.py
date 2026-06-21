from __future__ import annotations
from typing import Dict
import cv2
import numpy as np


def mse(reference: np.ndarray, compared: np.ndarray) -> float:
    ref = reference.astype(np.float32)
    cmp_ = compared.astype(np.float32)
    return float(np.mean((ref - cmp_) ** 2))


def psnr(reference: np.ndarray, compared: np.ndarray) -> float:
    err = mse(reference, compared)
    if err == 0:
        return float("inf")
    return float(20 * np.log10(255.0 / np.sqrt(err)))

def entropy(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    hist /= (hist.sum() + 1e-12)
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))

def laplacian_variance(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def calculate_metrics(input_hazy: np.ndarray, output_img: np.ndarray) -> Dict[str, float]:
    return {
        "MSE_vs_Input": mse(input_hazy, output_img),
        "PSNR_vs_Input": psnr(input_hazy, output_img),
        "Entropy": entropy(output_img),
        "LaplacianVar": laplacian_variance(output_img),
    }
