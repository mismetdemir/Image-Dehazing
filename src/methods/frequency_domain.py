from __future__ import annotations
import cv2
import numpy as np


def homomorphic_filter(channel_u8: np.ndarray) -> np.ndarray:
    channel = channel_u8.astype(np.float32) / 255.0          #Normalizing the channel
    log_img = np.log1p(channel)         #Taking logarithm

    rows, cols = log_img.shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    vv, uu = np.meshgrid(v, u)
    d2 = uu**2 + vv**2

    # Filter Mask
    sigma = 55.0
    gamma_l = 0.95
    gamma_h = 1.20
    c = 0.8

    h = (gamma_h - gamma_l) * (1 - np.exp(-c * d2 / (2 * sigma * sigma))) + gamma_l


    fft = np.fft.fft2(log_img)          #Applying Fourier Transform
    fft_shift = np.fft.fftshift(fft)        #Shifting frequencies to center
    filtered = fft_shift * h            #Multiplying by filter mask
    out = np.fft.ifft2(np.fft.ifftshift(filtered))      #Applying inverse transform
    out = np.real(out)
    out = np.expm1(out)             #Applying exponential to go back

    out = (out - out.min()) / (out.max() - out.min() + 1e-8)    #8 - Normalizing
    return (out * 255).astype(np.uint8)

def dehaze_frequency(image_bgr: np.ndarray) -> np.ndarray:
    #1 - BGR to YCrCb (Y = luminance/brightness, Cr,Cb = color information)
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0]

    #2 - Homomorphic filtering
    y_filtered = homomorphic_filter(y)

    #3 - Applying CLAHE
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    y_filtered = clahe.apply(y_filtered)

    ycrcb[:, :, 0] = y_filtered

    #4 - Back to BGR
    out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    #5 - Bilateral filtering
    out = cv2.bilateralFilter(out, 5, 20, 20)

    return out

def get_frequency_steps(image_bgr: np.ndarray):
    steps = []

    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0]
    steps.append(("Y Channel", y))

    y_filtered = homomorphic_filter(y)
    steps.append(("Homomorphic Filter", y_filtered))

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    y_clahe = clahe.apply(y_filtered)
    steps.append(("CLAHE on Y", y_clahe))

    ycrcb[:, :, 0] = y_clahe
    out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    steps.append(("Back to BGR", out))

    out = cv2.bilateralFilter(out, 5, 20, 20)
    steps.append(("Frequency Final", out))

    return steps