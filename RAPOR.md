# Transfer Learning ile Görüntü Sınıflandırma Uygulama Raporu

**Proje:** `MobileNetV2` ve `EfficientNetV2B0` ile Karşılaştırmalı Çok Sınıflı Çiçek Görüntüsü Sınıflandırma  
**GitHub Deposu:** https://github.com/iismaili/Botanica-Classifier  
**Çalışma Ortamı:** Fedora Linux (KDE Plasma), Python 3.12 (izole `venv`), TensorFlow 2.22.0, NVIDIA GeForce RTX 5060 Laptop GPU  
**Tekrarlanabilirlik:** Tüm deneylerde `seed = 42` sabitlenmiştir.

---

## 1. Hangi problemi seçtiniz?

Bu çalışmada bilgisayarlı görü (Computer Vision) alanının temel problemlerinden biri olan **çok sınıflı denetimli görüntü sınıflandırma (multi-class supervised image classification)** problemi seçilmiştir. Amaç, doğal ortamlarda farklı ışık, açı, ölçek ve arka plan koşullarında çekilmiş çiçek fotoğraflarını **5 farklı botanik sınıftan** (`dandelion`, `daisy`, `tulips`, `sunflowers`, `roses`) hangisine ait olduğunu yüksek doğrulukla tahmin edebilen derin öğrenme modelleri geliştirmek ve bu modelleri aynı test protokolü altında karşılaştırmaktır.

Orta ölçekli bir veri setinde (3.670 görüntü) sıfırdan Evrişimli Sinir Ağı (CNN) eğitmek hem yüksek hesaplama maliyeti hem de aşırı öğrenme (overfitting) riski oluşturduğundan, büyük ölçekli ImageNet veri kümesinde öğrenilen düşük ve orta düzey görsel öznitelikleri hedef probleme aktaran **Aktarmalı Öğrenme (Transfer Learning)** yöntemi kullanılmıştır.

---

## 2. Hangi veri setini kullandınız?

Çalışmada TensorFlow Datasets (`tensorflow_datasets`) kataloğunda yer alan **`tf_flowers` (sürüm 3.0.1)** veri seti kullanılmıştır.

- **Veri Seti Bağlantısı (TFDS Kataloğu):** https://www.tensorflow.org/datasets/catalog/tf_flowers  
- **Kaynak Arşiv Bağlantısı:** https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz

### Veri Seti Açıklaması ve Bölümleme

`tf_flowers`, gerçek dünya fotoğraflarından oluşan toplam **3.670 adet RGB görüntü** ve **5 çiçek sınıfı** içermektedir. Veri sızıntısını (data leakage) önlemek amacıyla ham veri deterministik olarak **`%70` Eğitim**, **`%15` Doğrulama** ve **`%15` Test** alt kümelerine ayrılmış; tüm görüntüler `224 × 224` piksel boyutuna yeniden ölçeklenmiştir. Veri artırma (`RandomFlip`, `RandomRotation(0.15)`, `RandomZoom(0.15)`) yalnızca eğitim akışında aktif edilmiştir.

| Sınıf (İngilizce / Türkçe) | Eğitim (%70) | Doğrulama (%15) | Test (%15) | Toplam |
| :--- | :---: | :---: | :---: | :---: |
| `dandelion` (Karahindiba) | 639 | 147 | 112 | 898 |
| `tulips` (Lale) | 531 | 134 | 134 | 799 |
| `sunflowers` (Ayçiçeği) | 496 | 101 | 102 | 699 |
| `roses` (Gül) | 458 | 76 | 107 | 641 |
| `daisy` (Papatya) | 445 | 93 | 95 | 633 |
| **Toplam** | **2.569** | **551** | **550** | **3.670** |

---

## 3. Hangi hazır modelleri kullandınız?

Adil ve kapsamlı bir değerlendirme yapılabilmesi için **ImageNet** (1.000 sınıf, ~1,2 milyon görüntü) üzerinde önceden eğitilmiş **iki farklı hazır model** (`include_top=False`, `weights="imagenet"`) aynı veri ayrımı ve aynı sınıflandırma başlığıyla eğitilip karşılaştırılmıştır:

1. **`MobileNetV2`:** `2.257.984` dondurulmuş taban parametresi + `6.405` eğitilebilir sınıflandırma parametresi (Toplam: `2.264.389`, Model boyutu: `9,27 MB`).
2. **`EfficientNetV2B0`:** `5.919.312` dondurulmuş taban parametresi + `6.405` eğitilebilir sınıflandırma parametresi (Toplam: `5.925.717`, Model boyutu: `23,58 MB`).

Her iki modelde de ortak mimari akışı kullanılmıştır:
- `Input(224×224×3)` → `Data Augmentation (RandomFlip, RandomRotation, RandomZoom)` → Modelin kendi ön işleme ölçeklemesi → Dondurulmuş taban model (`trainable=False`, `training=False`) → `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(5, activation="softmax")`.
- Her iki model `Adam(learning_rate=0.001)` optimizasyon algoritması ve `SparseCategoricalCrossentropy` kaybı ile **10 epoch** eğitilmiş, en yüksek doğrulama doğruluğunu veren kontrol noktaları kaydedilmiş ve kazanan model (`EfficientNetV2B0`) `flower_classifier.keras` olarak saklanmıştır.

---

## 4. Neden bu modelleri tercih ettiniz?

1. **`MobileNetV2` (Verimlilik Odaklı Referans Model):** Derinlik bazlı ayrılabilir evrişimler (Depthwise Separable Convolutions) ve ters artık bloklar (Inverted Residual Blocks) ile çok düşük parametre sayısı (`2,26M`) ve küçük dosya boyutu (`9,27 MB`) sunar. Hızlı eğitim ve mobil/kenar cihaz dağıtımı için güçlü bir referans çizgisi (baseline) oluşturur.
2. **`EfficientNetV2B0` (Doğruluk ve Genelleme Odaklı Modern Mimari):** Fused-MBConv katmanları, Squeeze-and-Excitation (kanal dikkat mekanizması) ve bileşik ölçekleme (compound scaling) tasarımı sayesinde çiçek yaprak dokusu ve çanak geometrisi gibi ince ayrımlı (fine-grained) görsel özellikleri çok daha yüksek isabetle ayrıştırır.
3. **Bilimsel Karşılaştırma:** İki farklı nesil ve mimari yaklaşımı birebir aynı veri ayrımı (`seed=42`) ve hiperparametrelerle kıyaslamak, doğruluk ile hesaplama/boyut maliyeti arasındaki dengeyi nicel olarak doğrulamamızı sağlamıştır.

---

## 5. Modellerinizin elde ettiği başarı sonucu nedir?

Her iki model eğitim boyunca **hiç görmediği 550 görüntülük test seti** üzerinde değerlendirilmiş ve aşağıdaki gerçek sonuçlar elde edilmiştir:

### İki Modelin Karşılaştırmalı Test Sonuçları

| Metrik | `MobileNetV2` | `EfficientNetV2B0` *(Kazanan Model)* | Fark |
| :--- | :---: | :---: | :---: |
| **Test Doğruluğu (Accuracy)** | `%88,73` (`488/550`) | **`%93,45`** (`514/550`) | **`+4,72` puan** |
| **Yanlış Tahmin Sayısı** | `62` | **`36`** | **`%41,9` daha az hata** |
| **Test Kaybı (Loss)** | `0,3131` | **`0,2009`** | **`-0,1122`** |
| **Makro Ortalama Kesinlik** | `0,8858` | **`0,9351`** | **`+0,0493`** |
| **Makro Ortalama Duyarlılık** | `0,8909` | **`0,9354`** | **`+0,0445`** |
| **Makro Ortalama F1-Skoru** | `0,8875` | **`0,9352`** | **`+0,0477`** |
| **En İyi Doğrulama Doğruluğu** | `%88,75` (Epoch 6) | **`%92,92`** (Epoch 9) | **`+4,17` puan** |
| **Model Dosya Boyutu** | **`9,27 MB`** | `23,58 MB` | `MobileNetV2` 2,5× daha küçük |

### Sınıf Bazlı Test Performansı Karşılaştırması

| Sınıf | `MobileNetV2` F1 | `EfficientNetV2B0` Precision | `EfficientNetV2B0` Recall | `EfficientNetV2B0` F1 | Test Örnek Sayısı |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Papatya (`daisy`) | `0,8844` | `0,9479` | `0,9579` | **`0,9529`** | 95 |
| Karahindiba (`dandelion`) | `0,9333` | `0,9459` | `0,9375` | **`0,9417`** | 112 |
| Gül (`roses`) | `0,8585` | `0,9346` | `0,9346` | **`0,9346`** | 107 |
| Lale (`tulips`) | `0,8672` | `0,9254` | `0,9254` | **`0,9254`** | 134 |
| Ayçiçeği (`sunflowers`) | `0,8942` | `0,9216` | `0,9216` | **`0,9216`** | 102 |
| **Genel (Macro Avg)** | **`0,8875`** | **`0,9351`** | **`0,9354`** | **`0,9352`** | **550** |

### Eğitim Eğrileri ve Model Karşılaştırması

![Eğitim ve Doğrulama Grafikleri](egitim_sonucu.png)

![Model Karşılaştırma Grafiği](model_karsilastirma.png)

`egitim_sonucu.png` incelendiğinde, `MobileNetV2`'nin 6. epoch'ta `%88,75` doğrulama doğruluğuna ulaştıktan sonra doğrulama kaybında hafif bir yükseliş (`0,3354` → `0,3605`) yaşadığı; buna karşılık `EfficientNetV2B0`'ın 10 epoch boyunca eğitim ve doğrulama eğrilerini neredeyse üst üste götürerek (`val_loss = 0,2071`, `test_loss = 0,2009`, `test_accuracy = %93,45`) çok daha güçlü ve istikrarlı bir genelleme sağladığı görülmektedir.

---

## 6. Model hangi örneklerde hata yaptı?

En iyi performansı gösteren **`EfficientNetV2B0`** modelinin görülmemiş test setinden seçilen **4 doğru** ve **2 yanlış** tahmini `tahmin_ornekleri.png` dosyasında, her iki modelin tüm test seti üzerindeki hata dağılımı ise `karisiklik_matrisi.png` dosyasında görselleştirilmiştir.

![Test Seti Tahmin Örnekleri](tahmin_ornekleri.png)

### Üretilen Yanlış Tahmin Görsellerinin Ayrıntılı Analizi (`tahmin_ornekleri.png`)

1. **Örnek #5 (Test İndeksi: 0) — Gerçek: Papatya (`daisy`) → Tahmin: Lale (`tulips`) | Güven: `%64,8`** *(Gerçek sınıf olasılığı: `%13,0`)*
   - **Görsel Hata Analizi:** Fotoğraf, üzerinde su damlası bulunan yumuşak pembe taç yaprakların ekstrem makro (çok yakın plan) çekimidir. Papatyanın ayırt edici sarı merkez diski ve radyal çiçek silueti kadrajda yer almadığı için insan gözüyle dahi türünü belirlemek zordur; pürüzsüz pembe yaprak yüzeyi lale taç yaprağı dokusuyla karıştırılmıştır.

2. **Örnek #6 (Test İndeksi: 53) — Gerçek: Gül (`roses`) → Tahmin: Lale (`tulips`) | Güven: `%48,0`** *(Gerçek sınıf olasılığı: `%22,4`)*
   - **Görsel Hata Analizi:** Turuncu masa örtüsü üzerindeki cam vazoda, ince uzun yeşil saplar ve dar yapraklar arasında duran kırmızı gül buketidir. Orta/uzak mesafe çekimi ve vazodaki uzun saplı düzenleme nedeniyle güllerin karakteristik katmanlı spiral yapısı seçilememiş, kırmızı lale demeti olarak sınıflandırılmıştır. Güven skorunun `%48,0` gibi düşük bir seviyede kalması modelin bu sınır vakadaki belirsizliğini göstermektedir.

### Karışıklık Matrisleri Üzerinden Karşılaştırmalı Hata Örüntüsü (`karisiklik_matrisi.png`)

![Karışıklık Matrisleri Karşılaştırması](karisiklik_matrisi.png)

- **`MobileNetV2` (62 hata):** En yoğun karışıklık **Lale (`tulips`) ↔ Gül (`roses`)** arasında gerçekleşmiştir (12 lale → gül, 8 gül → lale; toplam 20 hata, tüm hataların `%32,3`'ü).
- **`EfficientNetV2B0` (36 hata):** Toplam hata sayısını **`%41,9` azaltmıştır**. Özellikle `tulips` ↔ `roses` hataları 20'den **9**'a (4+5) düşmüş, `daisy` F1 skoru `0,8844` → `0,9529`'a, `roses` F1 skoru ise `0,8585` → `0,9346`'ya yükselmiştir. Kalan 36 hatanın önemli kısmı `tulips` → `sunflowers` (5), `sunflowers` → `dandelion` (5) ve `roses` → `tulips` (5) gibi renk ve uzak ölçek benzerliği yüksek örneklerde toplanmıştır.

---

## 7. Sizce uygulama nasıl geliştirilebilir?

Elde edilen **`%93,45`** test doğruluğunu **`%96+`** düzeyine taşımak ve kalan sınır hatalarını azaltmak için şu geliştirmeler uygulanabilir:

1. **İki Aşamalı İnce Ayar (Fine-Tuning):** Her iki modelde de taban omurgalar tamamen dondurulmuştur (`trainable=False`). `EfficientNetV2B0`'ın son 30–50 katmanını açıp çok düşük öğrenme oranı (`1e-5` – `5e-5`) ve `CosineDecay` zamanlayıcısıyla ek 5–10 epoch ince ayar yapmak, ince yaprak dokularında belirgin ek kazanım sağlayacaktır.
2. **Topluluk Öğrenmesi (Ensemble / Soft Voting):** `EfficientNetV2B0` ve `MobileNetV2` (veya üçüncü bir mimari olarak `ConvNeXtTiny` / `ViT`) modellerinin softmax olasılıklarını birleştirmek, özellikle düşük güvenli sınır vakalarda (`%45–%65` güven aralığı) kararlılığı artırır.
3. **Renk Önyargısını Azaltan Veri Artırma ve Düzenlileştirme:** `RandomBrightness`, `RandomContrast`, `MixUp` / `CutMix` ve etiket yumuşatma (`label_smoothing=0.1`) ile modelin yalnızca baskın renklere (sarı/kırmızı) dayanması engellenip şekil/geometri özelliklerine odaklanması güçlendirilebilir.
4. **Daha Yüksek Giriş Çözünürlüğü ve Test-Time Augmentation (TTA):** `260×260` veya `300×300` giriş çözünürlüğü ile tahmin sırasında yatay çevirme ve çoklu kırpım ortalaması (TTA) kullanmak uzak çekim buket/tarla fotoğraflarında doğruluğu artırır.
5. **Üretim Dağıtımı ve Model Sıkıştırma:** Yüksek doğruluk gereken bulut/masaüstü uygulamalarında `EfficientNetV2B0`, düşük gecikme ve küçük boyut gereken mobil/gömülü cihazlarda ise TFLite FP16/INT8 kuantalamalı `MobileNetV2` seçilerek ihtiyaca uygun dağıtım yapılabilir.
