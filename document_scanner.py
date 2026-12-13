"""
Belge tarayıcı: fotoğraftaki kâğıdı bulur, perspektifini düzeltir
ve taranmış gibi siyah-beyaz bir çıktı üretir.

Kullanım:
    python document_scanner.py belge.jpg
Çıktılar:
    debug_edges.png, debug_mask.png (gerekirse), debug_contour.png,
    warped.png, scanned.png
"""
import sys

import cv2
import numpy as np


def order_points(pts):
    """
    4 köşeyi şu sıraya koyar: sol üst, sağ üst, sağ alt, sol alt.
    - x + y en küçük olan -> sol üst, en büyük olan -> sağ alt
    - y - x en küçük olan -> sağ üst, en büyük olan -> sol alt
    """
    pts = pts.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # sol üst
    rect[2] = pts[np.argmax(s)]   # sağ alt

    d = np.diff(pts, axis=1).ravel()  # y - x
    rect[1] = pts[np.argmin(d)]   # sağ üst
    rect[3] = pts[np.argmax(d)]   # sol alt
    return rect


def four_point_transform(image, pts):
    """Sıralanmış 4 köşeyi düz bir dikdörtgene dönüştürür (homografi)."""
    rect = order_points(pts)
    tl, tr, br, bl = rect

    # Çıktı genişliği: üst ve alt kenarın uzun olanı
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    # Çıktı yüksekliği: sol ve sağ kenarın uzun olanı
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

    dst = np.array([[0, 0],
                    [width - 1, 0],
                    [width - 1, height - 1],
                    [0, height - 1]], dtype=np.float32)

    # 4 nokta eşleşmesinden 3x3 perspektif (homografi) matrisi
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (width, height))


def touches_border(contour, shape, margin=3):
    """Kontur görüntünün kenarına değiyor mu? (masa kenarı, parlama vb.)"""
    x, y, w, h = cv2.boundingRect(contour)
    H, W = shape[:2]
    return x <= margin or y <= margin or x + w >= W - margin or y + h >= H - margin


def quad_from_mask(mask, min_area):
    """
    İkili maskedeki, yeterince büyük, 4 köşeli en büyük konturu döndürür.

    RETR_LIST kullanıyoruz: kâğıdın kenar çizgisine dışarıdan küçük
    çıkıntılar (parlama, masa kenarı) bağlansa bile, çizginin İÇ tarafındaki
    kontur temiz bir dörtgen olarak kalır. Görüntünün kenarına değen
    konturlar ise belge değil, büyük ihtimalle arka plandır.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours
                if cv2.contourArea(c) >= min_area and not touches_border(c, mask.shape)]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours[:5]:
        peri = cv2.arcLength(c, True)
        # Konturu daha az noktalı bir çokgene yaklaştır.
        # 0.02 değeri: çevrenin %2'si kadar sapmaya izin ver.
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx

    # 4 köşe çıkmadıysa: en büyük uygun konturu saran
    # en küçük döndürülmüş dikdörtgeni kullan
    if contours:
        return cv2.boxPoints(cv2.minAreaRect(contours[0])).astype(np.int32)
    return None


def find_document_contour(gray):
    """
    Belgeyi iki yöntemle arar ve ilk başarılı olanı döndürür:
      1) Otomatik eşikli Canny ile kenar tabanlı arama
      2) Otsu eşiklemesiyle "kâğıt arka plandan daha parlak" varsayımı
    Belgenin görüntünün en az %20'sini kaplaması beklenir; böylece
    küçük bir parlama ya da leke yanlışlıkla belge sanılmaz.
    """
    min_area = 0.20 * gray.shape[0] * gray.shape[1]

    # Kâğıttaki yazı ve çizimleri silmek için gri tonda closing:
    # ince koyu çizgiler kaybolur, kâğıdın kenarı kalır.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    clean = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=3)
    clean = cv2.GaussianBlur(clean, (7, 7), 0)

    # Yöntem 1: kenar tabanlı. Canny eşiklerini yüksekten düşüğe dener:
    # kontrastlı fotoğraflarda ilk denemede bulunur, açık renkli bir
    # masadaki beyaz kâğıt gibi düşük kontrastlı durumlarda düşük
    # eşiklere inilir.
    for low, high in [(75, 200), (50, 150), (30, 90), (15, 45), (8, 24)]:
        edges = cv2.Canny(clean, low, high)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        quad = quad_from_mask(edges, min_area)
        if quad is not None:
            cv2.imwrite("debug_edges.png", edges)
            print(f"Belge kenar tespitiyle bulundu (Canny {low}, {high}).")
            return quad
    cv2.imwrite("debug_edges.png", edges)

    # Yöntem 2: parlaklık tabanlı (Otsu eşikleme)
    _, mask = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    cv2.imwrite("debug_mask.png", mask)
    quad = quad_from_mask(mask, min_area)
    if quad is not None:
        print("Belge parlaklık eşiklemesiyle bulundu.")
    return quad


def main():
    if len(sys.argv) < 2:
        print("Kullanım: python document_scanner.py belge.jpg")
        sys.exit(1)

    original = cv2.imread(sys.argv[1])
    if original is None:
        print("Görüntü okunamadı:", sys.argv[1])
        sys.exit(1)

    # 1) İşlemi hızlandırmak için küçültülmüş kopya üzerinde çalış
    target_h = 500.0
    ratio = original.shape[0] / target_h
    small = cv2.resize(original, (int(original.shape[1] / ratio), int(target_h)))

    # 2) Gri ton -> belgeyi bul (ayrıntılar find_document_contour içinde)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # 3) Belgenin konturunu bul
    doc = find_document_contour(gray)
    if doc is None:
        print("Belge bulunamadı. Kâğıdı daha koyu bir zemine koyup,")
        print("kenarlarının tamamı kadrajda olacak şekilde tekrar çek.")
        sys.exit(1)

    debug = small.copy()
    cv2.drawContours(debug, [doc.reshape(-1, 1, 2).astype(np.int32)], -1, (0, 255, 0), 2)
    cv2.imwrite("debug_contour.png", debug)

    # 4) Köşeleri orijinal çözünürlüğe ölçekle ve perspektifi düzelt
    pts = doc.reshape(4, 2).astype(np.float32) * ratio
    warped = four_point_transform(original, pts)
    cv2.imwrite("warped.png", warped)

    # 5) Taranmış görünüm: adaptif eşikleme, gölgeli/eşitsiz ışıkta
    #    sabit eşiklemeden çok daha iyi sonuç verir
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    scanned = cv2.adaptiveThreshold(
        warped_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        21,   # komşuluk boyutu (tek sayı olmalı)
        10,   # ortalamadan çıkarılan sabit
    )
    cv2.imwrite("scanned.png", scanned)

    print("Bitti: debug_edges.png, debug_contour.png, warped.png, scanned.png")


if __name__ == "__main__":
    main()
