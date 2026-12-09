# Transfer Learning ile Görüntü Sınıflandırma Uygulama Raporu

**Proje:** `MobileNetV2` ile Çok Sınıflı Çiçek Görüntüsü Sınıflandırma  
**Çalışma Ortamı:** Fedora Linux (KDE Plasma), Python 3.12 (izole `venv`), TensorFlow 2.22.0, NVIDIA GeForce RTX 5060 Laptop GPU  
**Tekrarlanabilirlik:** Tüm rastgelelik süreçlerinde `seed = 42` sabitlenmiştir.

---

## 1. Hangi problemi seçtiniz?

Bu çalışmada bilgisayarlı görü (Computer Vision) alanının temel problemlerinden biri olan **çok sınıflı denetimli görüntü sınıflandırma (multi-class supervised image classification)** problemi seçilmiştir. Amaç, doğal ortamlarda farklı ışık, açı, ölçek ve arka plan koşulları altında çekilmiş çiçek fotoğraflarını **5 farklı botanik sınıftan** (`daisy`, `dandelion`, `roses`, `sunflowers`, `tulips`) hangisine ait olduğunu yüksek doğrulukla tahmin edebilen bir derin öğrenme modeli geliştirmektir.

Görüntü sınıflandırma probleminin sıfırdan (from scratch) bir Evrişimli Sinir Ağı (CNN) ile çözülmesi, yalnızca birkaç bin örneklik orta ölçekli veri kümelerinde hem yüksek hesaplama maliyeti hem de aşırı öğrenme (overfitting) riski doğurmaktadır. Bu nedenle büyük ölçekli bir görsel veri kümesinde öğrenilmiş düşük ve orta düzey öznitelikleri (kenarlar, dokular, renk geçişleri, şekil motifleri) yeni bir alana aktaran **Aktarmalı Öğrenme (Transfer Learning)** yaklaşımı uygulanmıştır.

---

## 2. Hangi veri setini kullandınız?

Çalışmada TensorFlow Datasets (`tensorflow_datasets`) kataloğunda yer alan **`tf_flowers` (sürüm 3.0.1)** veri seti kullanılmıştır.

- **Veri Seti Bağlantısı (TFDS Kataloğu):** https://www.tensorflow.org/datasets/catalog/tf_flowers  
- **Kaynak Arşiv Bağlantısı:** https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz

### Veri Seti Açıklaması ve Bölümleme

`tf_flowers`, gerçek dünya fotoğraflarından derlenmiş toplam **3.670 adet RGB görüntü** ve **5 çiçek sınıfı** içermektedir. Veri sızıntısını (data leakage) önlemek amacıyla ham veri deterministik olarak **`%70` Eğitim**, **`%15` Doğrulama** ve **`%15` Test** alt kümelerine ayrılmış; tüm görüntüler `224 × 224` piksel boyutuna yeniden ölçeklenmiştir. Veri artırma (`RandomFlip`, `RandomRotation`, `RandomZoom`) yalnızca eğitim akışında aktif edilmiştir.

| Sınıf (İngilizce / Türkçe) | Eğitim (%70) | Doğrulama (%15) | Test (%15) | Toplam |
| :--- | :---: | :---: | :---: | :---: |
| `dandelion` (Karahindiba) | 639 | 147 | 112 | 898 |
| `tulips` (Lale) | 531 | 134 | 134 | 799 |
| `sunflowers` (Ayçiçeği) | 496 | 101 | 102 | 699 |
| `roses` (Gül) | 458 | 76 | 107 | 641 |
| `daisy` (Papatya) | 445 | 93 | 95 | 633 |
| **Toplam** | **2.569** | **551** | **550** | **3.670** |

---

## 3. Hangi hazır modeli kullandınız?

Öznitelik çıkarıcı (feature extractor) taban model olarak **ImageNet** (1.000 sınıf, ~1,2 milyon görüntü) veri seti üzerinde önceden eğitilmiş **`MobileNetV2`** mimarisi kullanılmıştır (`include_top=False`, `weights="imagenet"`).

Kurulan uçtan uca Transfer Learning mimarisi şu katmanlardan oluşmaktadır:

1. **Giriş Katmanı:** `Input(shape=(224, 224, 3))`
2. **Veri Artırma Bloğu (yalnızca eğitimde aktif):** `RandomFlip("horizontal")` → `RandomRotation(0.15)` → `RandomZoom(0.15)`
3. **Ön İşleme Ölçeklemesi:** `Rescaling(1/127.5, offset=-1.0)` (piksel değerlerini `MobileNetV2` standardı olan `[-1, 1]` aralığına taşır)
4. **Dondurulmuş Taban Model:** `MobileNetV2` (`trainable=False`, `training=False` ile BatchNormalization istatistikleri korunur; **2.257.984** eğitilmeyen parametre)
5. **Sınıflandırma Başlığı:** `GlobalAveragePooling2D()` → `Dropout(0.3)` → `Dense(5, activation="softmax")` (**6.405** eğitilebilir parametre)

Model, `Adam(learning_rate=0.001)` optimizasyon algoritması ve `SparseCategoricalCrossentropy` kayıp fonksiyonu ile **10 epoch** boyunca eğitilmiş; en yüksek doğrulama doğruluğunu elde eden ağırlıklar `flower_classifier.keras` dosyasına kaydedilmiştir.

---

## 4. Neden bu modeli tercih ettiniz?

`MobileNetV2` mimarisinin tercih edilmesinin temel teknik gerekçeleri şunlardır:

1. **Derinlik Bazlı Ayrılabilir Evrişim (Depthwise Separable Convolutions) ve Ters Artık Bloklar (Inverted Residual Blocks):** Standart CNN mimarilerine (örn. VGG16 veya ResNet50) kıyasla parametre sayısı (~2,26 milyon) ve kayan nokta işlem yükü (FLOPs) çok daha düşüktür.
2. **Yüksek Doğruluk / Verimlilik Dengesi:** Hafif yapısına rağmen ImageNet üzerinde güçlü görsel temsiller öğrenmiştir; çiçek yaprağı dokuları, simetrik merkez desenleri ve renk dağılımları gibi görsel öznitelikleri yüksek doğrulukla yakalayabilmektedir.
3. **Orta Ölçekli Veri Setlerinde Düşük Aşırı Öğrenme Riski:** 2.569 eğitim örneği bulunan bir problemde çok yüksek kapasiteli bir omurga yerine dondurulmuş `MobileNetV2` + `GlobalAveragePooling2D` + `Dropout(0.3)` kombinasyonu genelleme başarısını korur.
4. **Hızlı Eğitim ve Gerçek Zamanlı Dağıtım Uygunluğu:** GPU üzerinde her bir epoch birkaç saniyede tamamlanmakta, elde edilen `.keras` modeli mobil/gömülü cihazlara (TFLite / Edge) rahatlıkla uyarlanabilmektedir.

---

## 5. Modelinizin elde ettiği başarı sonucu nedir?

Model, eğitim süreci boyunca **hiç görmediği 550 görüntülük test seti** üzerinde değerlendirilmiş ve aşağıdaki gerçek sonuçlar elde edilmiştir:

- **Test Doğruluğu (Test Accuracy):** **`%88,73`** (`488 / 550` doğru tahmin, `62` yanlış tahmin)
- **Test Kaybı (Test Loss):** **`0,3131`**
- **Makro Ortalama F1-Skoru:** **`0,8875`**
- **Ağırlıklı Ortalama F1-Skoru:** **`0,8870`**
- **En İyi Doğrulama Başarısı:** 6. epoch'ta **`%88,75`** doğrulama doğruluğu (`val_loss = 0,3419`) elde edilmiş ve bu en iyi kontrol noktası test değerlendirmesi için kullanılmıştır.

### Sınıf Bazlı Test Performansı

| Sınıf | Kesinlik (Precision) | Duyarlılık (Recall) | F1-Skoru | Test Örnek Sayısı |
| :--- | :---: | :---: | :---: | :---: |
| Karahindiba (`dandelion`) | 0,9292 | 0,9375 | **0,9333** | 112 |
| Ayçiçeği (`sunflowers`) | 0,8774 | 0,9118 | **0,8942** | 102 |
| Papatya (`daisy`) | 0,8462 | 0,9263 | **0,8844** | 95 |
| Lale (`tulips`) | 0,9098 | 0,8284 | **0,8672** | 134 |
| Gül (`roses`) | 0,8667 | 0,8505 | **0,8585** | 107 |
| **Genel (Accuracy / Macro Avg)** | **0,8858** | **0,8909** | **0,8875** | **550** |

### Eğitim Eğrileri Değerlendirmesi

![Eğitim ve Doğrulama Grafikleri](egitim_sonucu.png)

`egitim_sonucu.png` incelendiğinde eğitim doğruluğunun 1. epoch'taki `%65,86` seviyesinden 10. epoch sonunda `%93,23`'e düzenli biçimde yükseldiği; doğrulama doğruluğunun ise 6. epoch'ta `%88,75` ile tepe noktasına ulaştıktan sonra yatay seyrettiği (hafif aşırı öğrenme eğilimi) görülmektedir. `ModelCheckpoint` mekanizması sayesinde en iyi genelleme performansına sahip 6. epoch ağırlıkları saklanmış, böylece doğrulama (`%88,75`) ve test (`%88,73`) doğrulukları neredeyse birebir örtüşmüştür.

---

## 6. Model hangi örneklerde hata yaptı?

Test setinden seçilen **4 doğru** ve **2 yanlış** tahmin örneği `tahmin_ornekleri.png` dosyasında, tüm sınıflar arasındaki hata dağılımı ise `karisiklik_matrisi.png` dosyasında görselleştirilmiştir.

![Test Seti Tahmin Örnekleri](tahmin_ornekleri.png)

### Üretilen Yanlış Tahmin Görsellerinin Ayrıntılı Analizi (`tahmin_ornekleri.png`)

1. **Örnek #5 (Test İndeksi: 417) — Gerçek: Ayçiçeği (`sunflowers`) → Tahmin: Lale (`tulips`) | Güven: `%70,6`** *(Gerçek sınıf olasılığı: `%22,7`)*
   - **Görsel Hata Analizi:** Görüntü, yakın plan bir çiçek fotoğrafı yerine açık hava sanat/pazar çadırı, insanlar, mavi tente ve parlak kırmızı-sarı masa örtüleri içeren oldukça karmaşık bir sahnedir. Gerçek etiketi veren ayçiçeği motifi yalnızca alt kısımda çerçeveli küçük bir tablo içerisinde ve son derece düşük piksel oranında kalmaktadır. Model, çiçeği arka plandan izole edemediği ve sahnedeki canlı kırmızı/sarı renk blokları lale sınıfındaki parlak renkli kompozisyonları andırdığı için yanlışlıkla `tulips` tahmininde bulunmuştur. Bu örnek, gerçek dünya veri setlerindeki **karmaşık arka plan (cluttered background)** ve **zayıf/gürültülü etiketleme (noisy label)** zorluğunu açıkça göstermektedir.

2. **Örnek #6 (Test İndeksi: 91) — Gerçek: Lale (`tulips`) → Tahmin: Ayçiçeği (`sunflowers`) | Güven: `%50,7`** *(Gerçek sınıf olasılığı: `%43,6`)*
   - **Görsel Hata Analizi:** Görüntü, arka planda karlı dağlar ve mavi gökyüzü bulunan çok geniş açılı bir çiçek tarlası manzarasıdır; ön planda ise sıkışık biçimde dizilmiş yüzlerce **parlak sarı** (ve gerisinde turuncu) lale yer almaktadır. Kamera mesafesi çok uzak olduğundan tekil lale çanaklarının karakteristik şekli ve taç yaprak geometrisi seçilememekte, sahneye yoğun sarı renk dokusu hâkim olmaktadır. Model, sarı renk baskınlığı nedeniyle tarlayı ayçiçeği tarlasıyla karıştırmıştır. Bununla birlikte güven skorunun yalnızca `%50,7` olması ve gerçek sınıf olan `tulips` olasılığının `%43,6` ile hemen arkasından gelmesi, modelin bu sınır vakada ciddi belirsizlik yaşadığını ortaya koymaktadır.

### Karışıklık Matrisi Üzerinden Genel Hata Örüntüsü (`karisiklik_matrisi.png`)

![Karışıklık Matrisi](karisiklik_matrisi.png)

Test setindeki toplam **62 hatanın** dağılımı incelendiğinde, modelin en çok zorlandığı sınıf çiftleri şunlardır:

- **Lale (`tulips`) ↔ Gül (`roses`):** 12 lale görüntüsü gül olarak, 8 gül görüntüsü ise lale olarak sınıflandırılmıştır (toplam **20 hata**, tüm hataların **`%32,3`'ü**). Özellikle kırmızı, pembe ve turuncu tonlardaki yakın çekim veya yarı açılmış gonca formundaki gül ve lale görselleri renk ve katmanlı taç yaprak dokusu açısından güçlü görsel örtüşme göstermektedir.
- **Karahindiba (`dandelion`) ↔ Papatya (`daisy`):** Karşılıklı toplam **8 hata** (4+4). İnce, ışınsal (radyal) taç yaprak dizilimine sahip sarı/beyaz çiçek formları özellikle düşük çözünürlüklü veya bulanık karelerde karıştırılabilmektedir.
- **En Yüksek Ayırt Edicilik:** Karahindiba (`F1 = 0,9333`) ve Ayçiçeği (`F1 = 0,8942`) sınıfları, belirgin tohum başı ve koyu merkez disk dokuları sayesinde en yüksek başarımla sınıflandırılmıştır.

---

## 7. Sizce uygulama nasıl geliştirilebilir?

Elde edilen `%88,73` test doğruluğunu `%93–%96+` bandına taşımak ve gözlemlenen hata türlerini azaltmak için şu somut geliştirmeler uygulanabilir:

1. **İki Aşamalı İnce Ayar (Fine-Tuning):** Mevcut çalışmada `MobileNetV2` taban katmanları tamamen dondurulmuştur (`trainable=False`). İlk aşama tamamlandıktan sonra `MobileNetV2`'nin son 30–40 katmanını açıp çok düşük bir öğrenme oranı (`1e-5` – `5e-5`) ve `CosineDecay` öğrenme oranı zamanlayıcısı ile 5–10 epoch daha ince ayar yapmak, özellikle `tulips` ↔ `roses` gibi ince ayrımlı (fine-grained) sınıflarda belirgin artış sağlar.
2. **Öğrenme Oranı Zamanlama ve Erken Durdurma (Callbacks):** `ReduceLROnPlateau` ve `EarlyStopping(restore_best_weights=True)` eklenerek 6. epoch sonrasında gözlenen doğrulama kaybı yükselişi engellenebilir.
3. **Gelişmiş Veri Artırma ve Düzenlileştirme (Regularization):** Renk önyargısını (ör. sarı lalenin ayçiçeği sanılması) kırmak için `RandomContrast`, `RandomBrightness`, `MixUp` / `CutMix` ve etiket yumuşatma (`label_smoothing=0.1`) teknikleri uygulanabilir; böylece model renkten çok geometrik şekle ve yaprak dokusuna odaklanmaya zorlanır.
4. **Daha Güçlü Omurga Mimarileri ve Topluluk (Ensemble) Yaklaşımı:** `EfficientNetV2B0/B2`, `ConvNeXtTiny` veya `Vision Transformer (ViT)` gibi modern önceden eğitilmiş modeller kıyaslanabilir; yüksek çözünürlüklü girişler (`256×256` veya `300×300`) uzak çekim tarla sahnelerindeki küçük çiçek detaylarını daha iyi korur.
5. **Veri Kalitesi Denetimi ve Test-Time Augmentation (TTA):** Örnek #5 gibi gürültülü veya alakasız arka planlı görsellerin veri temizliği (ör. nesne tespiti/kırpma veya güven tabanlı gürültü filtresi) ile ayıklanması ve tahmin aşamasında Test-Time Augmentation (aynı görüntünün yatay çevrilmiş/yakınlaştırılmış versiyonlarının olasılık ortalamasını alma) kullanılması test kararlılığını daha da artıracaktır.
