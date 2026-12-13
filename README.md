# Document Scanner with OpenCV

A classical computer vision pipeline that turns a phone photo of a sheet of paper into a flat, scanner-like black-and-white image. No deep learning, only OpenCV and NumPy.

| Detected edges | Detected document | Scanned output |
|:---:|:---:|:---:|
| ![edges](examples/debug_edges.png) | ![contour](examples/debug_contour.png) | ![scanned](examples/scanned.png) |

## How it works

1. **Resize:** Work on a 500 px tall copy for speed, keeping the scale ratio to map corners back to the full-resolution image.
2. **Grayscale:** Detection only needs brightness differences, not color.
3. **Remove handwriting:** Grayscale morphological closing (9×9, 3 iterations) erases thin dark strokes on the paper so only the paper's border remains, followed by a Gaussian blur.
4. **Find the paper's border:**
   - Canny edge detection with a threshold ladder, from `(75, 200)` down to `(8, 24)`, until a valid document is found.
   - Fallback: Otsu thresholding, assuming the paper is brighter than the background.
5. **Find the 4 corners:** Contours are extracted with `RETR_LIST`, filtered (must cover at least 20% of the image and must not touch the image border), then simplified with `approxPolyDP`. The largest 4-point polygon is the document. If none is found, `minAreaRect` of the largest candidate is used.
6. **Order the corners:** Top-left has the smallest `x + y`, bottom-right the largest; top-right has the smallest `y − x`, bottom-left the largest.
7. **Perspective correction:** A 3×3 homography is computed from the 4 point pairs (`getPerspectiveTransform`) and applied to the original full-resolution image (`warpPerspective`).
8. **Scanned look:** Adaptive Gaussian thresholding (block size 21, C = 10) handles uneven lighting and shadows, which a single global threshold cannot.

## Problems I ran into

**1. Low contrast: white paper on a light marble table**
With fixed Canny thresholds `(75, 200)`, the paper's border was not detected at all. Only the handwriting produced edges, and the program mistook a small glare spot for the document.
*Fix:* Erase handwriting with morphological closing, try progressively lower Canny thresholds, and reject candidates smaller than 20% of the image.

**2. Edge "leaks" to the image border**
The paper's border was detected, but small edge fragments from a glare spot and the table edge connected it to the image border. `RETR_EXTERNAL` returned the outermost contour, which was the whole frame.
*Fix:* Use `RETR_LIST` so the inner side of the paper's border is available as a clean quadrilateral, and discard contours that touch the image border.

Debug images (`debug_edges.png`, `debug_contour.png`) were essential for finding both issues.

## Bonus: Convolution from scratch

`convolution.py` implements 2D convolution with NumPy and compares it against `cv2.filter2D` using blur, Sobel-X and sharpen kernels. The maximum difference is below `1e-4` (floating-point rounding only).

It also demonstrates that `cv2.filter2D` (like convolution layers in CNNs) actually computes **correlation**: the kernel is not flipped. For symmetric kernels such as blur this makes no difference, but for Sobel the sign of the result is inverted.

## Usage

```bash
pip install -r requirements.txt

python document_scanner.py path/to/photo.jpg
python convolution.py path/to/photo.jpg
```

Outputs (written to the current folder):

| File | Description |
|---|---|
| `debug_edges.png` | Edge map used to find the document |
| `debug_mask.png` | Otsu mask (only if the fallback method was used) |
| `debug_contour.png` | Detected document outline (green) |
| `warped.png` | Perspective-corrected color image |
| `scanned.png` | Final black-and-white scan |
| `out_*.png` | Results of the hand-written convolution |

**Tip:** For best results, photograph the paper on a darker background with all four corners in the frame.

## Tech stack

Python, OpenCV, NumPy