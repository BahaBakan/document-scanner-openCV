"""
NumPy ile 2D konvolüsyon (elle yazılmış) ve cv2.filter2D ile karşılaştırma.

Kullanım:
    python convolution.py resim.jpg
"""
import sys

import cv2
import numpy as np


def correlate2d(image, kernel):
    """
    cv2.filter2D'nin yaptığı işlem: kernel'i görüntü üzerinde kaydırıp
    her konumda eleman eleman çarpıp toplar (kernel ÇEVRİLMEZ).
    Derin öğrenmedeki "konvolüsyon" katmanları da aslında bunu yapar.
    """
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2

    # Kenarlarda taşmamak için padding. 'reflect' modu, OpenCV'nin
    # varsayılan kenar davranışı (BORDER_REFLECT_101) ile aynıdır.
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode="reflect")

    H, W = image.shape
    out = np.zeros((H, W), dtype=np.float32)

    # Her piksel için ayrı döngü yerine kernel'in her elemanı için döngü:
    # kernel[i, j] ağırlığını, görüntünün (i, j) kadar kaydırılmış haline
    # çarpıp topluyoruz. Sonuç aynı, ama çok daha hızlı.
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + H, j:j + W]

    return out


def convolve2d(image, kernel):
    """
    Matematiksel (gerçek) konvolüsyon: kernel 180 derece çevrilir,
    sonra korelasyon uygulanır. Simetrik kernel'lerde (blur gibi)
    iki işlem aynı sonucu verir; Sobel gibi simetrik olmayanlarda
    sonucun işareti değişir.
    """
    return correlate2d(image, np.flip(kernel))


def main():
    if len(sys.argv) < 2:
        print("Kullanım: python convolution.py resim.jpg")
        sys.exit(1)

    img = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Görüntü okunamadı:", sys.argv[1])
        sys.exit(1)
    img = img.astype(np.float32)

    kernels = {
        "blur_3x3": np.ones((3, 3), dtype=np.float32) / 9,
        "sobel_x": np.array([[-1, 0, 1],
                             [-2, 0, 2],
                             [-1, 0, 1]], dtype=np.float32),
        "sharpen": np.array([[0, -1, 0],
                             [-1, 5, -1],
                             [0, -1, 0]], dtype=np.float32),
    }

    for name, k in kernels.items():
        mine = correlate2d(img, k)
        ref = cv2.filter2D(img, cv2.CV_32F, k)
        diff = np.abs(mine - ref).max()
        print(f"{name:10s} -> benim ile OpenCV arasındaki en büyük fark: {diff:.6f}")

        # Görselleştirme için 0-255 aralığına getir
        vis = cv2.convertScaleAbs(mine)
        cv2.imwrite(f"out_{name}.png", vis)

    # Korelasyon ile gerçek konvolüsyon farkı (Sobel'de işaret ters döner)
    corr = correlate2d(img, kernels["sobel_x"])
    conv = convolve2d(img, kernels["sobel_x"])
    print("Sobel: korelasyon == -konvolüsyon ?", np.allclose(corr, -conv, atol=1e-3))


if __name__ == "__main__":
    main()