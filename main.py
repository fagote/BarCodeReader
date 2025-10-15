import cv2
import numpy as np

# Carregar imagem 
img = cv2.imread('images/barcode2.jpg')

# Converter para tons de cinza
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Filtrar linhas verticais 
# Detectar bordas 
sobelx = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)

# Normalizar para 0–255
sobelx = cv2.convertScaleAbs(sobelx)

# Binarizar imagem 
_, binary = cv2.threshold(sobelx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Dilatação horizontal
# Kernel horizontal para unir linhas próximas
kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 1))
dilated = cv2.dilate(binary, kernel_dilate, iterations=2)

# Erosão 
kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
eroded = cv2.erode(dilated, kernel_erode, iterations=1)

# Encontrar contornos 
contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Desenhar retângulos ao redor das regiões detectadas 
for c in contours:
    x, y, w, h = cv2.boundingRect(c)
    # Filtrar regiões muito pequenas
    if w > 50 and h > 20:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2.imshow("Original", img)
cv2.imshow("Sobel Vertical", sobelx)
cv2.imshow("Binarizado", binary)
cv2.imshow("Dilatação", dilated)
cv2.imshow("Erosão", eroded)
cv2.waitKey(0)
cv2.destroyAllWindows()
