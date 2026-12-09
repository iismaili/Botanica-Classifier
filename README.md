# Botanica-Classifier — Transfer Learning ile Görüntü Sınıflandırma

**Ders / Uygulama Ödevi:** Transfer Learning ile Çok Sınıflı Görüntü Sınıflandırma  
**Model:** `MobileNetV2` (ImageNet ön eğitimli) + Özel Sınıflandırma Başlığı  
**Veri Seti:** `tf_flowers` (5 sınıf, 3.670 gerçek dünya çiçek görüntüsü)  
**Test Doğruluğu (Görülmemiş Veri):** **`%88,73`** (`488 / 550` doğru tahmin | Makro F1: **`0,8875`**)  
**Çalışma Ortamı:** Fedora Linux (KDE Plasma), Python 3.12 (`venv`), TensorFlow `2.22.0`, NVIDIA GeForce RTX 5060 Laptop GPU, sabit `seed=42`

---

## Ödev Soruları ve Kısa Değerlendirme

### 1. Hangi problemi seçtiniz?
Bilgisayarlı görü (Computer Vision) alanının temel görevlerinden biri olan **çok sınıflı denetimli görüntü sınıflandırma (multi-class image classification)** problemi seçilmiştir. Amaç, farklı ışık, arka plan, açı ve uzaklık koşullarında çekilmiş çiçek fotoğraflarını **5 farklı botanik sınıftan** (`dandelion`, `daisy`, `tulips`, `sunflowers`, `roses`) hangisine ait olduğunu yüksek doğrulukla tahmin etmektir. Orta ölçekli bir veri kümesinde sıfırdan CNN eğitmenin yaratacağı yüksek hesaplama maliyeti ve aşırı öğrenme (overfitting) riskini azaltmak amacıyla **Transfer Learning (Aktarmalı Öğrenme)** yaklaşımı uygulanmıştır.

---

### 2. Hangi veri setini kullandınız?
TensorFlow Datasets (`tensorflow_datasets`) kataloğunda yer alan **`tf_flowers` (v3.0.1)** veri seti kullanılmıştır.

- **Veri Seti Kataloğu (TFDS):** https://www.tensorflow.org/datasets/catalog/tf_flowers
- **Ham Veri Arşivi:** https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz

`tf_flowers` veri seti, toplam **3.670 adet RGB görüntü** ve **5 çiçek sınıfı** içerir. Veri sızıntısını (data leakage) önlemek için ham görüntüler deterministik olarak **`%70` Eğitim**, **`%15` Doğrulama** ve **`%15` Test** (modelin eğitim boyunca hiç görmediği örnekler) şeklinde bölünmüş ve `224 × 224` piksel boyutuna ölçeklenmiştir.

| Sınıf (İngilizce / Türkçe) | Eğitim (%70) | Doğrulama (%15) | Test (%15) | Toplam |
| :--- | :---: | :---: | :---: | :---: |
| `dandelion` (Karahindiba) | 639 | 147 | 112 | 898 |
| `tulips` (Lale) | 531 | 134 | 134 | 799 |
| `sunflowers` (Ayçiçeği) | 496 | 101 | 102 | 699 |
| `roses` (Gül) | 458 | 76 | 107 | 641 |
| `daisy` (Papatya) | 445 | 93 | 95 | 633 |
| **Toplam** | **2.569** | **551** | **550** | **3.670** |

---

### 3. Hangi hazır modeli kullandınız?
ImageNet (1.000 sınıf, ~1,2 milyon görüntü) üzerinde önceden eğitilmiş **`MobileNetV2`** (`include_top=False`, `weights="imagenet"`) modeli kullanılmıştır.

**Transfer Learning Mimarisi:**
1. **Giriş Katmanı:** `Input(shape=(224, 224, 3))`
2. **Veri Artırma (yalnızca eğitimde aktif):** `RandomFlip("horizontal")` → `RandomRotation(0.15)` → `RandomZoom(0.15)`
3. **Ön İşleme Ölçeklemesi:** `Rescaling(1/127.5, offset=-1.0)` (`[0, 255]` → `[-1, 1]`)
4. **Dondurulmuş Taban Model:** `MobileNetV2` (`trainable=False`, **2.257.984** dondurulmuş parametre)
5. **Sınıflandırma Başlığı:** `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(5, activation="softmax")` (**6.405** eğitilebilir parametre)

Model `Adam(learning_rate=0.001)` optimizasyon algoritması ve `SparseCategoricalCrossentropy` kayıp fonksiyonu ile **10 epoch** eğitilmiş, en yüksek doğrulama başarısını veren ağırlıklar [`flower_classifier.keras`](flower_classifier.keras) dosyasına kaydedilmiştir.

---

### 4. Neden bu modeli tercih ettiniz?
- **Yüksek Verimlilik / Hafif Mimari:** Derinlik bazlı ayrılabilir evrişimler (Depthwise Separable Convolutions) ve ters artık bloklar (Inverted Residual Blocks) sayesinde VGG16 veya ResNet50 gibi ağır modellere kıyasla çok daha az parametre (~2,26M) ve işlem maliyeti gerektirir.
- **Güçlü Görsel Öznitelik Aktarımı:** ImageNet üzerinde öğrenilen kenar, doku, renk geçişi ve şekil temsilleri çiçek türlerinin ayrıştırılmasına doğrudan aktarılabilir.
- **Orta Ölçekli Veri Setlerinde Düşük Aşırı Öğrenme Riski:** 2.569 eğitim görüntüsüyle dondurulmuş `MobileNetV2` + `GlobalAveragePooling2D` + `Dropout(0.3)` yapısı güçlü bir genelleme sağlar.
- **Hızlı Eğitim ve Gerçek Zamanlı Kullanım:** RTX GPU üzerinde her epoch birkaç saniyede tamamlanır; eğitilen model düşük boyutu (`9,3 MB`) sayesinde mobil ve kenar (edge) cihazlara kolayca dağıtılabilir.

---

### 5. Modelinizin elde ettiği başarı sonucu nedir?

Modelin daha önce **hiç görmediği 550 görüntülük test seti** üzerindeki sonuçları:

- **Test Doğruluğu (Accuracy):** **`%88,73`** (`488 / 550` doğru, `62` yanlış tahmin)
- **Test Kaybı (Loss):** **`0,3131`**
- **Makro Ortalama F1-Skoru:** **`0,8875`** | **Ağırlıklı Ortalama F1-Skoru:** **`0,8870`**
- **En İyi Doğrulama Doğruluğu:** **`%88,75`** (6. epoch — doğrulama ve test skorları neredeyse birebir örtüşerek yüksek genelleme başarısı göstermiştir)

| Sınıf | Kesinlik (Precision) | Duyarlılık (Recall) | F1-Skoru | Test Örneği |
| :--- | :---: | :---: | :---: | :---: |
| Karahindiba (`dandelion`) | 0,9292 | 0,9375 | **0,9333** | 112 |
| Ayçiçeği (`sunflowers`) | 0,8774 | 0,9118 | **0,8942** | 102 |
| Papatya (`daisy`) | 0,8462 | 0,9263 | **0,8844** | 95 |
| Lale (`tulips`) | 0,9098 | 0,8284 | **0,8672** | 134 |
| Gül (`roses`) | 0,8667 | 0,8505 | **0,8585** | 107 |
| **Genel (Accuracy / Macro Avg)** | **0,8858** | **0,8909** | **0,8875** | **550** |

#### Eğitim ve Doğrulama Grafiği (`egitim_sonucu.png`)

![Eğitim ve Doğrulama Grafikleri](egitim_sonucu.png)

---

### 6. Model hangi örneklerde hata yaptı?

Test setinden seçilen **4 doğru** ve **2 yanlış** olmak üzere toplam **6 örnek tahmin** aşağıda yer almaktadır (`tahmin_ornekleri.png`):

![Test Seti Tahmin Örnekleri ve Hata Analizi](tahmin_ornekleri.png)

#### Yanlış Tahminlerin Görsel Hata Analizi
1. **Örnek #5 (Test İndeksi: 417) — Gerçek: Ayçiçeği (`sunflowers`) → Tahmin: Lale (`tulips`) | Güven: `%70,6`** *(Gerçek sınıf olasılığı: `%22,7`)*
   - Görüntü yakın plan bir çiçek yerine insanların, mavi çadırın ve parlak kırmızı/sarı masa örtülerinin bulunduğu karmaşık bir açık hava pazar sahnesidir; ayçiçekleri alt bölümde küçük bir tablonun içinde kalmıştır. Arka plan gürültüsü ve parlak kırmızı-sarı renk blokları modeli yanlışlıkla `tulips` sınıfına yönlendirmiştir.
2. **Örnek #6 (Test İndeksi: 91) — Gerçek: Lale (`tulips`) → Tahmin: Ayçiçeği (`sunflowers`) | Güven: `%50,7`** *(Gerçek sınıf olasılığı: `%43,6`)*
   - Uzak mesafeden çekilmiş geniş açılı bir sarı/turuncu lale tarlası fotoğrafıdır. Tekil lale çanaklarının geometrisi uzaklık nedeniyle seçilemediğinden baskın parlak sarı renk dokusu modele ayçiçeği tarlasını çağrıştırmıştır. Olasılıkların çok yakın olması (`%50,7` vs `%43,6`) modelin bu sınır örnekte kararsız kaldığını göstermektedir.

#### Genel Karışıklık Matrisi Analizi (`karisiklik_matrisi.png`)

![Test Seti Karışıklık Matrisi](karisiklik_matrisi.png)

Test setindeki toplam **62 yanlış tahmin** incelendiğinde en sık karıştırılan sınıf çifti **Lale (`tulips`) ↔ Gül (`roses`)** olmuştur (12 lale → gül, 8 gül → lale; toplam 20 hata, tüm hataların **`%32,3`'ü**). Kırmızı ve pembe tonlardaki yarı açılmış gonca formundaki güller ile laleler renk ve taç yaprak dokusu açısından yüksek görsel benzerlik göstermektedir. En yüksek başarı ise belirgin dokusu sayesinde **Karahindiba (`F1 = 0,9333`)** ve **Ayçiçeği (`F1 = 0,8942`)** sınıflarında elde edilmiştir.

---

### 7. Sizce uygulama nasıl geliştirilebilir?
1. **İki Aşamalı İnce Ayar (Fine-Tuning):** Dondurulmuş `MobileNetV2`'nin son 30–40 katmanını açıp düşük öğrenme oranı (`1e-5` – `5e-5`) ve `CosineDecay` zamanlayıcısıyla ek 5–10 epoch ince ayar yapmak, özellikle `tulips` ↔ `roses` ayrımını belirgin biçimde güçlendirir.
2. **Gelişmiş Veri Artırma ve Düzenlileştirme:** `RandomBrightness`, `RandomContrast`, `MixUp` / `CutMix` ve etiket yumuşatma (`label_smoothing=0.1`) ile modelin renk önyargısı azaltılıp yapısal şekil özniteliklerine odaklanması sağlanabilir.
3. **Öğrenme Oranı Zamanlama ve Erken Durdurma:** `ReduceLROnPlateau` ve `EarlyStopping(restore_best_weights=True)` ile 6. epoch sonrasında görülen doğrulama kaybı artışı önlenebilir.
4. **Daha Güçlü Omurga Mimarileri ve Yüksek Çözünürlük:** `EfficientNetV2B0/B2`, `ConvNeXtTiny` veya `ViT` gibi modern modellerin `256×256` / `300×300` çözünürlükle kıyaslanması uzak çekim tarla görüntülerindeki küçük çiçek detaylarını daha iyi korur.
5. **Veri Temizliği ve Test-Time Augmentation (TTA):** Gürültülü/alakasız arka planlı örneklerin filtrelenmesi ve test aşamasında birden fazla görüntü kırpımı/çevirmesinin olasılık ortalamasının alınması (TTA) tahmin kararlılığını artıracaktır.

---

## Proje Yapısı

```text
Botanica-Classifier/
├── main.py                     # Uçtan uca eğitim, değerlendirme ve görselleştirme giriş betiği
├── src/
│   ├── __init__.py
│   ├── config.py               # Hiperparametreler, sabit yollar, seed=42 ve GPU/CPU yapılandırması
│   ├── data.py                 # tf_flowers yükleme ve %70 / %15 / %15 ayrımı
│   ├── model.py                # Dondurulmuş MobileNetV2 + Veri Artırma + Sınıflandırma başlığı
│   ├── evaluate.py             # Test değerlendirmesi, metrik raporu ve 4 doğru / 2 yanlış örnek seçimi
│   └── visualize.py            # 300 DPI grafik, 2x3 tahmin tablosu ve karışıklık matrisi üretimi
├── requirements.txt            # Sabitlenmiş Python paket bağımlılıkları
├── flower_classifier.keras     # Eğitilmiş en iyi model dosyası (6. epoch ağırlıkları)
├── egitim_sonucu.png           # Eğitim/doğrulama doğruluk ve kayıp grafikleri (300 DPI)
├── tahmin_ornekleri.png        # 4 doğru + 2 yanlış test tahmini (2x3 görsel tablo, 300 DPI)
├── karisiklik_matrisi.png      # Test seti karışıklık matrisi (300 DPI)
├── sonuc_ozeti.json            # Tüm sayısal eğitim ve test metriklerinin JSON özeti
├── RAPOR.md                    # Classroom teslimi için ayrıntılı akademik ödev raporu
└── README.md                   # Ödev açıklamaları, sonuçlar ve kurulum kılavuzu
```

---

## Kurulum ve Çalıştırma

```bash
# 1. Depoyu klonlayın
git clone https://github.com/iismaili/Botanica-Classifier.git
cd Botanica-Classifier

# 2. İzole Python (3.10 - 3.12) sanal ortamı oluşturun ve etkinleştirin
python3.12 -m venv venv
source venv/bin/activate

# 3. Bağımlılıkları kurun
pip install -r requirements.txt

# 4. Eğitim, test değerlendirmesi ve görsel üretimini baştan sona çalıştırın
python main.py
```

> **Not:** `main.py` ilk çalıştırıldığında `tf_flowers` veri setini ve `MobileNetV2` ImageNet ağırlıklarını otomatik olarak indirir; NVIDIA GPU mevcutsa dinamik VRAM tahsisi (`memory_growth=True`) ile otomatik kullanır, yoksa CPU üzerinde sorunsuz çalışır.
