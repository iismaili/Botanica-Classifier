"""MobileNetV2 tabanlı Transfer Learning mimarisi ve eğitim süreci."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers

from src.config import DROPOUT_RATE, EPOCHS, IMG_SHAPE, LEARNING_RATE, MODEL_PATH, SEED


def build_transfer_learning_model(num_classes: int) -> tf.keras.Model:
    """ImageNet ağırlıklı MobileNetV2 taban modeli ile sınıflandırıcı oluşturur.

    Mimari Akışı:
        1. Giriş katmanı (224x224x3)
        2. Veri artırma katmanları (RandomFlip, RandomRotation, RandomZoom) - yalnızca eğitimde aktif
        3. MobileNetV2 ön işleme ölçeklemesi ([0, 255] -> [-1, 1])
        4. Dondurulmuş MobileNetV2 taban modeli (include_top=False, weights='imagenet')
        5. GlobalAveragePooling2D
        6. Dropout(0.3)
        7. Dense(num_classes, activation='softmax')

    Args:
        num_classes: Hedef sınıf sayısı (tf_flowers için 5).

    Returns:
        Derlenmiş (compiled) Keras modeli.
    """
    # Veri artırma (Data Augmentation) katmanları — aşırı öğrenmeyi (overfitting) azaltır
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=SEED, name="random_flip"),
            layers.RandomRotation(0.15, seed=SEED, name="random_rotation"),
            layers.RandomZoom(0.15, seed=SEED, name="random_zoom"),
        ],
        name="data_augmentation",
    )

    # ImageNet ağırlıklı hazır MobileNetV2 modeli (üst sınıflandırma katmanı hariç)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    # Taban model ağırlıklarını dondur (Transfer Learning / Feature Extraction aşaması)
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMG_SHAPE, name="input_image")
    x = data_augmentation(inputs)
    # MobileNetV2 beklentisi olan [-1, 1] aralığına ölçekleme (Lambda yerine güvenli katman)
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")(x)
    # training=False: dondurulmuş BatchNormalization istatistiklerini korur
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(DROPOUT_RATE, seed=SEED, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_FlowerClassifier")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_and_save_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int = EPOCHS,
    save_path: Path = MODEL_PATH,
) -> tf.keras.callbacks.History:
    """Modeli eğitir ve en iyi doğrulama doğruluğunu veren modeli diske kaydeder.

    Args:
        model: Derlenmiş Keras modeli.
        train_ds: Eğitim veri kümesi.
        val_ds: Doğrulama veri kümesi.
        epochs: Toplam eğitim döngüsü (epoch) sayısı.
        save_path: Eğitilmiş modelin kaydedileceği .keras dosya yolu.

    Returns:
        Eğitim geçmişi (Keras History nesnesi).
    """
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(save_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        )
    ]

    print(f"\n[EĞİTİM] Model {epochs} epoch boyunca eğitiliyor...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    # En iyi doğrulama başarısını elde eden kontrol noktasını yükle ve doğrula
    if save_path.exists():
        best_model = tf.keras.models.load_model(save_path)
        model.set_weights(best_model.get_weights())
        print(f"[KAYIT] En iyi doğrulama ağırlıkları '{save_path.name}' dosyasından yüklendi.")
    else:
        model.save(save_path)
        print(f"[KAYIT] Model '{save_path.name}' olarak kaydedildi.")

    return history
