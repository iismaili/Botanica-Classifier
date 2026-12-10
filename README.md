# Botanica-Classifier — Transfer Learning ile Çoklu Model Görüntü Sınıflandırma

**Ders / Uygulama Ödevi:** Transfer Learning ile Görüntü Sınıflandırma (`MobileNetV2` vs `EfficientNetV2B0`)  
**Veri Seti:** `tf_flowers` (5 sınıf, 3.670 gerçek dünya çiçek görüntüsü — `%70` Eğitim / `%15` Doğrulama / `%15` Test)  
**Karşılaştırılan Hazır Modeller:** **`MobileNetV2`** (`%88,73` Test Doğruluğu) & **`EfficientNetV2B0`** (**`%93,45` Test Doğruluğu — En İyi Model**)  
**Çalışma Ortamı:** Fedora Linux (KDE Plasma), Python 3.12 (`venv`), TensorFlow `2.22.0`, NVIDIA GeForce RTX 5060 Laptop GPU, sabit `seed=42`

---

## Modellerin Hızlı Karşılaştırma Özeti (Görülmemiş 550 Test Görüntüsü)

| Metrik | `MobileNetV2` | `EfficientNetV2B0` *(En İyi Model)* | Fark |
| :--- | :---: | :---: | :---: |
| **Test Doğruluğu (Accuracy)** | `%88,73` (`488/550`) | **`%93,45`** (`514/550`) | **`+4,72` puan** |
| **Yanlış Tahmin Sayısı** | `62` | **`36`** | **`%41,9` daha az hata** |
| **Test Kaybı (Loss)** | `0,3131` | **`0,2009`** | **`-0,1122`** |
| **Makro Ortalama F1-Skoru** | `0,8875` | **`0,9352`** | **`+0,0477`** |
| **En İyi Doğrulama Doğruluğu** | `%88,75` (Epoch 6) | **`%92,92`** (Epoch 9) | **`+4,17` puan** |
| **Toplam Parametre Sayısı** | `2.264.389` (`2,26M`) | `5.925.717` (`5,93M`) | Daha yüksek temsil kapasitesi |
| **Eğitilebilir Parametre Sayısı** | `6.405` | `6.405` | Aynı sınıflandırma başlığı |
| **Kaydedilen Model Boyutu** | **`9,27 MB`** | `23,58 MB` | MobileNetV2 daha hafif |

---

## Ödev Soruları ve Değerlendirme

### 1. Hangi problemi seçtiniz?
Bilgisayarlı görü (Computer Vision) alanının temel problemlerinden biri olan **çok sınıflı denetimli görüntü sınıflandırma (multi-class supervised image classification)** problemi seçilmiştir. Amaç, doğal ortamlarda farklı ışık, arka plan, açı ve uzaklık koşulları altında çekilmiş çiçek fotoğraflarını **5 farklı botanik sınıftan** (`dandelion`, `daisy`, `tulips`, `sunflowers`, `roses`) hangisine ait olduğunu yüksek doğrulukla tahmin etmektir.

Orta ölçekli bir görüntü veri kümesinde sıfırdan CNN eğitmek yüksek hesaplama maliyeti ve aşırı öğrenme (overfitting) riski taşır. Bu nedenle büyük ölçekli ImageNet veri kümesinde öğrenilen görsel temsilleri aktaran **Transfer Learning (Aktarmalı Öğrenme)** yaklaşımı uygulanmış ve tek bir modelle yetinilmeyip **iki farklı modern ön eğitimli mimari** adil koşullar altında (`seed=42`, aynı bölünme, aynı veri artırma ve sınıflandırma başlığı) karşılaştırılmıştır.

---

### 2. Hangi veri setini kullandınız?
TensorFlow Datasets (`tensorflow_datasets`) kataloğunda yer alan **`tf_flowers` (v3.0.1)** veri seti kullanılmıştır.

- **Veri Seti Kataloğu (TFDS):** https://www.tensorflow.org/datasets/catalog/tf_flowers
- **Ham Veri Arşivi:** https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz

`tf_flowers`, toplam **3.670 adet RGB görüntü** ve **5 çiçek sınıfı** içermektedir. Veri sızıntısını (data leakage) önlemek amacıyla ham veri deterministik olarak **`%70` Eğitim**, **`%15` Doğrulama** ve **`%15` Test** (modelin eğitim boyunca hiç görmediği örnekler) şeklinde bölünmüş ve tüm görüntüler `224 × 224` piksel boyutuna getirilmiştir.

| Sınıf (İngilizce / Türkçe) | Eğitim (%70) | Doğrulama (%15) | Test (%15) | Toplam |
| :--- | :---: | :---: | :---: | :---: |
| `dandelion` (Karahindiba) | 639 | 147 | 112 | 898 |
| `tulips` (Lale) | 531 | 134 | 134 | 799 |
| `sunflowers` (Ayçiçeği) | 496 | 101 | 102 | 699 |
| `roses` (Gül) | 458 | 76 | 107 | 641 |
| `daisy` (Papatya) | 445 | 93 | 95 | 633 |
| **Toplam** | **2.569** | **551** | **550** | **3.670** |

---

### 3. Hangi hazır modelleri kullandınız?
ImageNet (1.000 sınıf, ~1,2 milyon görüntü) ağırlıklarıyla önceden eğitilmiş **iki farklı hazır model** (`include_top=False`, `weights="imagenet"`) kullanılmış ve birebir karşılaştırılmıştır:

1. **`MobileNetV2`** (`2.257.984` dondurulmuş taban parametresi, `[-1, 1]` ölçekleme katmanı ile)
2. **`EfficientNetV2B0`** (`5.919.312` dondurulmuş taban parametresi, dahili ön işleme katmanı ile)

**Ortak Transfer Learning Mimarisi:**
1. **Giriş Katmanı:** `Input(shape=(224, 224, 3))`
2. **Veri Artırma (yalnızca eğitimde aktif):** `RandomFlip("horizontal")` → `RandomRotation(0.15)` → `RandomZoom(0.15)`
3. **Dondurulmuş Taban Model (`trainable=False`, `training=False`):** `MobileNetV2` veya `EfficientNetV2B0`
4. **Sınıflandırma Başlığı (`6.405` eğitilebilir parametre):** `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(5, activation="softmax")`

Her iki model `Adam(learning_rate=0.001)` ve `SparseCategoricalCrossentropy` ile **10 epoch** eğitilmiş, en yüksek doğrulama ağırlıkları ayrı ayrı kaydedilmiş (`mobilenetv2_flower_classifier.keras`, `efficientnetv2b0_flower_classifier.keras`) ve en başarılı model olan `EfficientNetV2B0` ayrıca [`flower_classifier.keras`](flower_classifier.keras) olarak saklanmıştır.

---

### 4. Neden bu modelleri tercih ettiniz?
- **`MobileNetV2` (Hafif / Hızlı Taban Çizgisi):** Derinlik bazlı ayrılabilir evrişimler (Depthwise Separable Convolutions) ve ters artık bloklar (Inverted Residuals) sayesinde çok düşük boyut (`9,27 MB`) ve yüksek çıkarım hızı sunar; mobil/kenar cihazlar için ideal referans modeldir.
- **`EfficientNetV2B0` (Modern Yüksek Doğruluk Mimarisi):** Google Brain tarafından geliştirilen Fused-MBConv blokları, Squeeze-and-Excitation (kanal dikkat mekanizması) ve bileşik ölçekleme (compound scaling) sayesinde orta boyutlu (`23,58 MB`) kalarak çok daha zengin ve ince ayrımlı (fine-grained) görsel öznitelikler çıkarır.
- **Karşılaştırmalı Değer:** İki mimariyi aynı veri ve aynı başlık üzerinde kıyaslamak, **model boyutu/hızı ile sınıflandırma doğruluğu arasındaki ödünleşimi (accuracy–efficiency trade-off)** deneysel olarak net biçimde ortaya koymuştur.

---

### 5. Modellerinizin elde ettiği başarı sonucu nedir?

Her iki model eğitim sürecinde hiç görmediği **550 görüntülük test seti** üzerinde değerlendirilmiştir:

- **`MobileNetV2`:** Test Doğruluğu **`%88,73`** (`488/550`), Test Kaybı `0,3131`, Makro F1 **`0,8875`**
- **`EfficientNetV2B0` (Kazanan Model):** Test Doğruluğu **`%93,45`** (`514/550`), Test Kaybı **`0,2009`**, Makro F1 **`0,9352`**

#### Sınıf Bazlı Test Performansı Karşılaştırması

| Sınıf | `MobileNetV2` F1 | `EfficientNetV2B0` Precision | `EfficientNetV2B0` Recall | `EfficientNetV2B0` F1 | Test Örneği |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Papatya (`daisy`) | `0,8844` | `0,9479` | `0,9579` | **`0,9529`** | 95 |
| Karahindiba (`dandelion`) | `0,9333` | `0,9459` | `0,9375` | **`0,9417`** | 112 |
| Gül (`roses`) | `0,8585` | `0,9346` | `0,9346` | **`0,9346`** | 107 |
| Lale (`tulips`) | `0,8672` | `0,9254` | `0,9254` | **`0,9254`** | 134 |
| Ayçiçeği (`sunflowers`) | `0,8942` | `0,9216` | `0,9216` | **`0,9216`** | 102 |
| **Makro Ortalama** | **`0,8875`** | **`0,9351`** | **`0,9354`** | **`0,9352`** | **550** |

#### Eğitim ve Doğrulama Eğrileri Karşılaştırması (`egitim_sonucu.png`)

![Eğitim ve Doğrulama Grafikleri](egitim_sonucu.png)

> `egitim_sonucu.png` incelendiğinde, `MobileNetV2` 6. epoch sonrasında doğrulama kaybında hafif yükselme (aşırı öğrenme eğilimi) gösterirken, `EfficientNetV2B0` 10 epoch boyunca eğitim ve doğrulama kaybını neredeyse üst üste düşürerek (`val_loss = 0,2071`, `test_loss = 0,2009`) çok daha kararlı genelleme sağlamıştır.

#### Model Performans Karşılaştırması (`model_karsilastirma.png`)

![Model Karşılaştırma Grafiği](model_karsilastirma.png)

---

### 6. Model hangi örneklerde hata yaptı?

En başarılı model olan **`EfficientNetV2B0`** için test setinden seçilen **4 doğru** ve **2 yanlış** olmak üzere toplam **6 örnek tahmin** aşağıda yer almaktadır (`tahmin_ornekleri.png`):

![Test Seti Tahmin Örnekleri ve Hata Analizi](tahmin_ornekleri.png)

#### Yanlış Tahminlerin Görsel Hata Analizi (`EfficientNetV2B0`)
1. **Örnek #5 (Test İndeksi: 0) — Gerçek: Papatya (`daisy`) → Tahmin: Lale (`tulips`) | Güven: `%64,8`** *(Gerçek sınıf olasılığı: `%13,0`)*
   - Görüntü, üzerinde su damlası bulunan yumuşak pembe taç yaprakların ekstrem makro (çok yakın plan) çekimidir. Papatyanın karakteristik sarı merkez diski ve genel çiçek silueti kadrajda yer almadığından pürüzsüz pembe yaprak dokusu lale yaprağıyla karıştırılmıştır.
2. **Örnek #6 (Test İndeksi: 53) — Gerçek: Gül (`roses`) → Tahmin: Lale (`tulips`) | Güven: `%48,0`** *(Gerçek sınıf olasılığı: `%22,4`)*
   - Turuncu masa örtüsü üzerindeki cam vazoda, ince uzun yeşil saplar ve yapraklar arasında duran kırmızı gül demetidir. Uzak/orta çekim açısı ve uzun yaprak düzeni nedeniyle güllerin katmanlı spiral yapısı belirgin seçilememiş ve vazo içindeki kırmızı lale buketi görünümüne benzetilmiştir; `%48,0` gibi düşük güven skoru modelin kararsızlığını yansıtmaktadır.

#### İki Modelin Karışıklık Matrisi Karşılaştırması (`karisiklik_matrisi.png`)

![Test Seti Karışıklık Matrisleri Karşılaştırması](karisiklik_matrisi.png)

- `MobileNetV2` toplam **62 hata** yapmış ve hataların `%32,3`'ü (20 hata) **`tulips` ↔ `roses`** karışıklığında yoğunlaşmıştır.
- `EfficientNetV2B0` toplam hatayı **36'ya** indirerek **`%41,9` hata azalması** sağlamış; özellikle `tulips` ↔ `roses` karışıklığını 20'den yalnızca **9**'a (4+5) düşürerek `roses` F1 skorunu `0,8585` → `0,9346` (+7,6 puan), `tulips` F1 skorunu ise `0,8672` → `0,9254` (+5,8 puan) düzeyine yükseltmiştir.
- `EfficientNetV2B0`'da kalan başlıca sınır hataları sarı/kırmızı benzerliği kaynaklı `tulips` → `sunflowers` (5), `sunflowers` → `dandelion` (5) ve `roses` → `tulips` (5) çiftlerindedir.

---

### 7. Sizce uygulama nasıl geliştirilebilir?
1. **İki Aşamalı İnce Ayar (Fine-Tuning):** Dondurulmuş `EfficientNetV2B0` omurgasının son 30–50 katmanını açıp düşük öğrenme oranı (`1e-5` – `5e-5`) ve `CosineDecay` zamanlayıcısıyla 5–10 epoch daha ince ayar yapmak, test doğruluğunu **`%95–%97`** bandına taşıyabilir.
2. **Model Topluluğu (Ensemble):** `MobileNetV2` ve `EfficientNetV2B0` modellerinin tahmin olasılıklarını ağırlıklı ortalama ile birleştirmek (soft voting), bireysel modellerin sınır vakalardaki hatalarını daha da azaltır.
3. **Gelişmiş Veri Artırma ve Düzenlileştirme:** `RandomBrightness`, `RandomContrast`, `MixUp` / `CutMix` ve etiket yumuşatma (`label_smoothing=0.1`) ile modelin renk önyargısı azaltılıp yapısal yaprak/çanak geometrisine odaklanması sağlanabilir.
4. **Yüksek Çözünürlük ve Test-Time Augmentation (TTA):** `260×260` veya `300×300` giriş çözünürlüğü ile tahmin sırasında birden fazla kırpım/çevirmenin olasılık ortalamasını almak uzak çekim buket/tarla fotoğraflarında doğruluğu artırır.
5. **Web / Mobil Dağıtım:** Yüksek doğruluk gereken sunucu uygulamalarında `EfficientNetV2B0`, düşük kaynaklı mobil/gömülü cihazlarda ise TFLite kuantalama (INT8/FP16) uygulanmış `MobileNetV2` tercih edilebilir.

---

## Proje Yapısı

```text
Botanica-Classifier/
├── main.py                                  # İki modelli uçtan uca eğitim, test ve karşılaştırma betiği
├── src/
│   ├── __init__.py
│   ├── config.py                            # Hiperparametreler, model tanımları, seed=42 ve GPU yapılandırması
│   ├── data.py                              # tf_flowers yükleme ve deterministik %70 / %15 / %15 ayrımı
│   ├── model.py                             # MobileNetV2 ve EfficientNetV2B0 mimarileri ve eğitim akışı
│   ├── evaluate.py                          # Test değerlendirmesi, çoklu model karşılaştırması ve örnek seçimi
│   └── visualize.py                         # 300 DPI karşılaştırma, eğitim eğrisi, karışıklık ve tahmin görselleri
├── requirements.txt                         # Sabitlenmiş Python paket bağımlılıkları
├── flower_classifier.keras                  # En iyi modelin (EfficientNetV2B0) kopyası (23,58 MB)
├── mobilenetv2_flower_classifier.keras      # Eğitilmiş MobileNetV2 modeli (9,27 MB)
├── efficientnetv2b0_flower_classifier.keras # Eğitilmiş EfficientNetV2B0 modeli (23,58 MB)
├── egitim_sonucu.png                        # İki modelin eğitim/doğrulama doğruluk ve kayıp grafikleri (300 DPI)
├── model_karsilastirma.png                  # Genel metrik ve sınıf bazlı F1 karşılaştırma grafiği (300 DPI)
├── karisiklik_matrisi.png                   # MobileNetV2 vs EfficientNetV2B0 karışıklık matrisleri (300 DPI)
├── tahmin_ornekleri.png                     # En iyi modelin 4 doğru + 2 yanlış test tahmini (2x3, 300 DPI)
├── sonuc_ozeti.json                         # Her iki modelin tüm sayısal metriklerinin JSON kaydı
├── RAPOR.md                                 # Classroom teslimi için ayrıntılı akademik rapor
└── README.md                                # Ödev açıklamaları, karşılaştırma sonuçları ve kurulum kılavuzu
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

# 4. Her iki modeli eğitip karşılaştırmak ve tüm çıktıları üretmek için çalıştırın
python main.py
```

> **Not:** `main.py` ilk çalıştırıldığında `tf_flowers` veri setini ve her iki modelin ImageNet ağırlıklarını otomatik indirir; NVIDIA GPU varsa otomatik olarak `memory_growth=True` ile GPU üzerinde, yoksa CPU üzerinde çalışır.
