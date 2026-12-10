"""MobileNetV2 ve EfficientNetV2B0 tabanlı Transfer Learning mimarileri ve eğitim süreci."""

from __future__ import annotations

import time
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers

from src.config import DROPOUT_RATE, EPOCHS, IMG_SHAPE, LEARNING_RATE, SEED, reset_seeds


def build_transfer_learning_model(
    num_classes: int,
    backbone: str = "mobilenetv2",
) -> tf.keras.Model:
    """Seçilen ImageNet ön eğitimli taban model ile sınıflandırıcı oluşturur.

    Desteklenen taban modeller:
        - "mobilenetv2": MobileNetV2 ([-1, 1] ölçekleme katmanı ile)
        - "efficientnetv2b0": EfficientNetV2B0 (dahili ön işleme ile [0, 255] giriş)

    Her iki modelde de adil karşılaştırma için birebir aynı veri artırma bloğu
    ve aynı sınıflandırma başlığı (GlobalAveragePooling2D -> Dropout(0.3) -> Dense(5, softmax))
    kullanılır.

    Args:
        num_classes: Hedef sınıf sayısı (tf_flowers için 5).
        backbone: Taban model anahtarı ("mobilenetv2" veya "efficientnetv2b0").

    Returns:
        Derlenmiş (compiled) Keras modeli.
    """
    reset_seeds(SEED)

    # Veri artırma (Data Augmentation) katmanları — yalnızca eğitimde aktiftir
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=SEED, name="random_flip"),
            layers.RandomRotation(0.15, seed=SEED, name="random_rotation"),
            layers.RandomZoom(0.15, seed=SEED, name="random_zoom"),
        ],
        name="data_augmentation",
    )

    inputs = tf.keras.Input(shape=IMG_SHAPE, name="input_image")
    x = data_augmentation(inputs)

    if backbone == "mobilenetv2":
        # MobileNetV2 beklentisi olan [-1, 1] aralığına ölçekleme (Lambda yerine güvenli katman)
        x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")(x)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=IMG_SHAPE,
            include_top=False,
            weights="imagenet",
        )
        model_name = "MobileNetV2_FlowerClassifier"
    elif backbone == "efficientnetv2b0":
        # EfficientNetV2B0 dahili ön işleme katmanı içerdiğinden [0, 255] girişini doğrudan kabul eder
        base_model = tf.keras.applications.EfficientNetV2B0(
            input_shape=IMG_SHAPE,
            include_top=False,
            weights="imagenet",
            include_preprocessing=True,
        )
        model_name = "EfficientNetV2B0_FlowerClassifier"
    else:
        raise ValueError(f"Desteklenmeyen taban model: {backbone}")

    # Taban model ağırlıklarını dondur (Transfer Learning / Feature Extraction)
    base_model.trainable = False

    # training=False: dondurulmuş BatchNormalization istatistiklerini korur
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(DROPOUT_RATE, seed=SEED, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=model_name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def count_parameters(model: tf.keras.Model) -> dict[str, int]:
    """Modelin toplam, eğitilebilir ve dondurulmuş parametre sayılarını döndürür."""
    trainable = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
    non_trainable = int(sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights))
    return {
        "total": trainable + non_trainable,
        "trainable": trainable,
        "non_trainable": non_trainable,
    }


def train_and_save_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    display_name: str,
    save_path: Path,
    epochs: int = EPOCHS,
) -> tuple[dict[str, list[float]], float]:
    """Modeli eğitir, en iyi doğrulama ağırlıklarını kaydeder ve eğitim süresini döndürür."""
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(save_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        )
    ]

    print(f"\n[EĞİTİM] {display_name} modeli {epochs} epoch boyunca eğitiliyor...")
    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    train_seconds = time.perf_counter() - t0

    # En iyi doğrulama başarısını elde eden kontrol noktasını yükle ve doğrula
    if save_path.exists():
        best_model = tf.keras.models.load_model(save_path)
        model.set_weights(best_model.get_weights())
        print(
            f"[KAYIT] {display_name} en iyi doğrulama ağırlıkları '{save_path.name}' "
            f"dosyasından yüklendi ({train_seconds:.1f} sn)."
        )
    else:
        model.save(save_path)
        print(f"[KAYIT] {display_name} modeli '{save_path.name}' olarak kaydedildi.")

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    return history_dict, float(train_seconds)
