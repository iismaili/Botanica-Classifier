"""Transfer Learning ile Görüntü Sınıflandırma (tf_flowers + MobileNetV2).

Bu betik, uçtan uca aşağıdaki adımları tekrarlanabilir (seed=42) şekilde çalıştırır:
1. Ortam, rastgelelik tohumu ve GPU/CPU yapılandırması
2. tf_flowers (5 sınıf) veri setinin indirilmesi ve %70 eğitim / %15 doğrulama / %15 test ayrımı
3. ImageNet ağırlıklı, dondurulmuş MobileNetV2 tabanlı sınıflandırma modelinin kurulması
4. Adam optimizer ile eğitim, modelin (flower_classifier.keras) ve eğitim grafiğinin (egitim_sonucu.png) kaydı
5. Görülmemiş test seti üzerinde değerlendirme, 4 doğru + 2 yanlış tahmin görselinin (tahmin_ornekleri.png)
   ve karışıklık matrisinin (karisiklik_matrisi.png) üretilmesi
"""

from __future__ import annotations

import time

from src.config import EPOCHS, MODEL_PATH, SEED, setup_environment
from src.data import load_and_prepare_datasets
from src.evaluate import evaluate_on_test_set, save_metrics_summary
from src.model import build_transfer_learning_model, train_and_save_model
from src.visualize import (
    plot_confusion_matrix,
    plot_prediction_examples,
    plot_training_history,
)


def main() -> None:
    """Uygulama boru hattını baştan sona çalıştırır."""
    start_time = time.perf_counter()

    # 1. Tekrarlanabilirlik (seed=42) ve donanım (GPU/CPU) kurulumu
    env_info = setup_environment(seed=SEED)

    # 2. Veri setini indir ve %70 eğitim, %15 doğrulama, %15 test olarak hazırla
    data_bundle = load_and_prepare_datasets()

    # 3. MobileNetV2 tabanlı Transfer Learning modelini oluştur
    model = build_transfer_learning_model(num_classes=data_bundle.num_classes)
    print("\n[MİMARİ] Model Özeti:")
    model.summary()

    # 4. Modeli eğit ve en iyi modeli flower_classifier.keras olarak kaydet
    history = train_and_save_model(
        model=model,
        train_ds=data_bundle.train_ds,
        val_ds=data_bundle.val_ds,
        epochs=EPOCHS,
        save_path=MODEL_PATH,
    )

    # 5. Eğitim/doğrulama doğruluk ve kayıp grafiklerini kaydet
    plot_training_history(history.history)

    # 6. Modelin hiç görmediği test seti üzerinde değerlendirme ve hata analizi yap
    eval_result = evaluate_on_test_set(
        model=model,
        test_ds=data_bundle.test_ds,
        class_names=data_bundle.class_names,
    )

    # 7. 4 doğru + 2 yanlış tahmin örneğini 2x3 görsel tablo olarak kaydet
    plot_prediction_examples(
        samples=eval_result.selected_samples,
        test_accuracy=eval_result.test_accuracy,
    )

    # 8. Karışıklık matrisini ve tüm metrik özetini kaydet
    plot_confusion_matrix(
        cm=eval_result.confusion_mat,
        class_names=data_bundle.class_names,
    )
    save_metrics_summary(
        env_info=env_info,
        split_counts=data_bundle.split_counts,
        class_distributions=data_bundle.class_distributions,
        class_names=data_bundle.class_names,
        history_dict=history.history,
        eval_result=eval_result,
    )

    elapsed = time.perf_counter() - start_time
    print(f"\n[TAMAMLANDI] Tüm boru hattı {elapsed:.1f} saniyede başarıyla tamamlandı.")


if __name__ == "__main__":
    main()
