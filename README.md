# 📸 License Plate Recognition Pipeline

YOLO tabanlı plaka tespiti + PaddleOCR ile karakter tanıma.  
Bu repo, araç plakalarının otomatik olarak **tespit** edilip **okunması** için uçtan uca bir pipeline içeriyor.

---

## 🚀 Özellikler
- **YOLO (Ultralytics)** ile plaka kutusu tespiti  
- **PaddleOCR** ile OCR (optik karakter tanıma)  
- **Preprocessing tricks**: CLAHE, adaptive threshold, unsharp masking  
- **Fallback mekanizması**: OCR confidence düşükse tekrar det+rec deneniyor  
- NumPy 2.x uyumluluk patch’i (PaddleOCR eski tip `np.int`/`np.bool` hatalarını atlatır)  

---

## 📂 Proje Yapısı
```
.
├── models/
│   └── best.pt          # YOLO eğitimli plaka dedektör ağırlıkları
├── scripts/
│   └── pipeline.py      # Ana pipeline
├── assets/
│   └── plate_dict.txt   # OCR için özelleştirilmiş dictionary (A-Z, 0-9)
├── dataset/
│   └── test/images/     # Test görselleri
└── results/
    └── out.jpg          # Çıktı örneği
```

---

## ⚙️ Gereksinimler
```
ultralytics
opencv-python
torch
torchvision
numpy==1.26.4
pandas
matplotlib
paddleocr==2.6.1.0
paddlepaddle==2.6.1
imgaug==0.4.0
```

---

## 🖼️ Kullanım
1. Repo’yu klonla ve bağımlılıkları kur:
```bash
pip install -r requirements.txt
```

2. `pipeline.py` içinde giriş resmi yolunu güncelle:
```python
IMG_PATH = "dataset/test/images/<gorsel>.jpg"
```

3. Çalıştır:
```bash
python scripts/pipeline.py
```

4. Sonuç:
- Plaka kutusu çizilmiş halde kaydedilir: `results/out.jpg`
- Terminalde tahmin edilen plaka ve confidence değeri loglanır.

---

## 🔮 Gelecek Geliştirmeler
- Daha iyi OCR doğruluğu için **Türk plakalarına özel dictionary**  
- **TensorRT export** ile hız optimizasyonu  
- **Video stream desteği** (gerçek zamanlı plaka okuma)  
- Confidence threshold + multiple crops → en güvenilir plaka metni seçme  

---

## 📌 Not
Bu proje bir **MVP**’dir. Bazı görüntülerde OCR hatalı sonuç döndürebilir.  
Future work kısmında belirtilen geliştirmelerle doğruluk artırılabilir.  
