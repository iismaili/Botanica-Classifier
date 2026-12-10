"""Transfer Learning ile Çoklu Model Görüntü Sınıflandırma (tf_flowers).

Bu betik, iki farklı ImageNet ön eğitimli hazır modeli (MobileNetV2 ve EfficientNetV2B0)
aynı deterministik %70 eğitim / %15 doğrulama / %15 test ayrımı (seed=42) üzerinde
uçtan uca eğitir, karşılaştırır ve tüm görsel/sayısal çıktıları üretir:
1. Ortam, rastgelelik tohumu ve otomatik NVIDIA GPU/CPU yapılandırması
2. tf_flowers (5 sınıf, 3.670 görüntü) veri setinin yüklenmesi ve ayrılması
3. MobileNetV2 ve EfficientNetV2B0 modellerinin kurulması, eğitilmesi ve kaydedilmesi
4. Görülmemiş test seti üzerinde karşılaştırmalı değerlendirme ve en iyi modelin
   flower_classifier.keras olarak saklanması
5. egitim_sonucu.png, model_karsilastirma.png, karisiklik_matrisi.png,
   tahmin_ornekleri.png ve sonuc_ozeti.json çıktılarının üretilmesi
"""

from __future__ import annotations

import shutil
import time

# Önbellek yollarını (KERAS_HOME, MPLCONFIGDIR, CUDA_CACHE_PATH) TensorFlow'dan önce ayarla
from src.config import (
    BEST_MODEL_PATH,
    EPOCHS,
    MODEL_SPECS,
    PROJECT_DIR,
    SEED,
    setup_environment,
)
import tensorflow as tf
from src.data import load_and_prepare_datasets
from src.evaluate import (
    EvaluationResult,
    evaluate_on_test_set,
    save_comparison_metrics_summary,
)
from src.model import (
    build_transfer_learning_model,
    count_parameters,
    train_and_save_model,
)
from src.visualize import (
    plot_confusion_matrices_comparison,
    plot_model_comparison_bars,
    plot_prediction_examples,
    plot_training_history_comparison,
)


def main() -> None:
    """İki modelli Transfer Learning boru hattını baştan sona çalıştırır."""
    start_time = time.perf_counter()

    # 1. Tekrarlanabilirlik (seed=42) ve donanım (GPU/CPU) kurulumu
    env_info = setup_environment(seed=SEED)

    # 2. Veri setini indir ve %70 eğitim, %15 doğrulama, %15 test olarak hazırla
    data_bundle = load_and_prepare_datasets()

    # 3. Her iki hazır modeli adil koşullar altında sırayla eğit ve test et
    results: list[EvaluationResult] = []
    for spec in MODEL_SPECS:
        model_key = spec["key"]
        display_name = spec["display_name"]
        save_path = PROJECT_DIR / spec["filename"]

        print("\n" + "#" * 72)
        print(f"### MODEL: {display_name} ({model_key})")
        print("#" * 72)

        model = build_transfer_learning_model(
            num_classes=data_bundle.num_classes,
            backbone=model_key,
        )
        param_counts = count_parameters(model)
        print(
            f"[MİMARİ] {display_name} — Toplam: {param_counts['total']:,} | "
            f"Eğitilebilir: {param_counts['trainable']:,} | "
            f"Dondurulmuş: {param_counts['non_trainable']:,}"
        )

        history, train_seconds = train_and_save_model(
            model=model,
            train_ds=data_bundle.train_ds,
            val_ds=data_bundle.val_ds,
            display_name=display_name,
            save_path=save_path,
            epochs=EPOCHS,
        )

        eval_result = evaluate_on_test_set(
            model=model,
            test_ds=data_bundle.test_ds,
            class_names=data_bundle.class_names,
            model_key=model_key,
            display_name=display_name,
            save_path=save_path,
            param_counts=param_counts,
            history=history,
            train_seconds=train_seconds,
        )
        results.append(eval_result)

        # İkinci modele geçmeden önce GPU/Keras oturum belleğini temizle
        del model
        tf.keras.backend.clear_session()

    # 4. En yüksek test doğruluğuna sahip modeli kazanan olarak seç ve flower_classifier.keras yap
    best_result = max(
        results,
        key=lambda r: (r.test_accuracy, float(r.classification_rep_dict["macro avg"]["f1-score"])),
    )
    shutil.copy2(PROJECT_DIR / best_result.model_path, BEST_MODEL_PATH)

    print("\n" + "=" * 72)
    print("KARŞILAŞTIRMALI MODEL ÖZETİ (TEST SETİ — 550 GÖRÜNTÜ)")
    print("=" * 72)
    for res in results:
        macro_f1 = float(res.classification_rep_dict["macro avg"]["f1-score"])
        marker = " <-- EN İYİ MODEL" if res.model_key == best_result.model_key else ""
        print(
            f"- {res.display_name:<18} | Val: %{res.best_val_accuracy * 100:5.2f} | "
            f"Test: %{res.test_accuracy * 100:5.2f} | Macro F1: {macro_f1:.4f} | "
            f"Loss: {res.test_loss:.4f} | Boyut: {res.model_size_mb:5.2f} MB{marker}"
        )
    print(f"[KAYIT] Kazanan model '{BEST_MODEL_PATH.name}' olarak kopyalandı.")

    # 5. Tüm görselleri ve birleşik metrik özetini üret
    plot_training_history_comparison(results)
    plot_model_comparison_bars(results, data_bundle.class_names)
    plot_confusion_matrices_comparison(results, data_bundle.class_names)
    plot_prediction_examples(best_result)
    save_comparison_metrics_summary(
        env_info=env_info,
        split_counts=data_bundle.split_counts,
        class_distributions=data_bundle.class_distributions,
        class_names=data_bundle.class_names,
        results=results,
        best_result=best_result,
    )

    elapsed = time.perf_counter() - start_time
    print(f"\n[TAMAMLANDI] İki modelli eğitim ve karşılaştırma boru hattı {elapsed:.1f} saniyede tamamlandı.")


if __name__ == "__main__":
    main()
