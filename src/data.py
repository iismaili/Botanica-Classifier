"""tf_flowers veri setinin indirilmesi, bölünmesi ve tf.data boru hattının hazırlanması."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from src.config import (
    BATCH_SIZE,
    DATASET_NAME,
    IMG_SIZE,
    SEED,
    TEST_SPLIT,
    TFDS_DATA_DIR,
    TRAIN_SPLIT,
    VAL_SPLIT,
)


@dataclass
class DatasetBundle:
    """Eğitim, doğrulama ve test veri kümeleri ile meta verileri taşır."""

    train_ds: tf.data.Dataset
    val_ds: tf.data.Dataset
    test_ds: tf.data.Dataset
    class_names: list[str]
    num_classes: int
    split_counts: dict[str, int]
    class_distributions: dict[str, dict[str, int]]


def _resize_to_uint8(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Görüntüyü hedef boyuta getirir ve bellek verimliliği için uint8 formatında tutar."""
    resized = tf.image.resize(image, IMG_SIZE, method="bilinear")
    resized = tf.cast(tf.clip_by_value(tf.round(resized), 0.0, 255.0), tf.uint8)
    return resized, label


def _cast_batch_to_float32(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Batchlenmiş görüntüleri model girişi için float32 formatına dönüştürür."""
    return tf.cast(image, tf.float32), label


def _inspect_split_distribution(
    raw_ds: tf.data.Dataset, class_names: list[str]
) -> tuple[int, dict[str, int]]:
    """Veri kümesindeki toplam örnek sayısını ve sınıf dağılımını hesaplar."""
    counts = np.zeros(len(class_names), dtype=np.int64)
    total = 0
    for _, label in raw_ds:
        idx = int(label.numpy())
        if 0 <= idx < len(class_names):
            counts[idx] += 1
            total += 1
        else:
            raise ValueError(f"Geçersiz etiket indeksi tespit edildi: {idx}")

    distribution = {name: int(counts[i]) for i, name in enumerate(class_names)}
    return total, distribution


def load_and_prepare_datasets() -> DatasetBundle:
    """tf_flowers veri setini indirir ve %70 eğitim, %15 doğrulama, %15 test olarak böler.

    Sızıntıyı (data leakage) önlemek için ayrım ham veri üzerinde deterministik
    olarak yapılır; veri artırma (augmentation) ise yalnızca model içindeki eğitim
    akışında uygulanır.

    Returns:
        Hazırlanmış tf.data.Dataset nesnelerini ve istatistikleri içeren DatasetBundle.
    """
    TFDS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[VERİ] '{DATASET_NAME}' veri seti indiriliyor / yükleniyor...")

    (raw_train, raw_val, raw_test), ds_info = tfds.load(
        DATASET_NAME,
        split=[TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT],
        data_dir=str(TFDS_DATA_DIR),
        with_info=True,
        as_supervised=True,
        shuffle_files=False,
    )

    class_names: list[str] = list(ds_info.features["label"].names)
    num_classes: int = ds_info.features["label"].num_classes

    # Her alt kümedeki örnek sayısı ve sınıf dağılımını kontrol et (eksik/hatalı etiket doğrulaması)
    train_count, train_dist = _inspect_split_distribution(raw_train, class_names)
    val_count, val_dist = _inspect_split_distribution(raw_val, class_names)
    test_count, test_dist = _inspect_split_distribution(raw_test, class_names)
    total_count = train_count + val_count + test_count

    print(f"[VERİ] Toplam Örnek : {total_count} | Sınıf Sayısı: {num_classes}")
    print(f"[VERİ] Sınıflar     : {', '.join(class_names)}")
    print(
        f"[VERİ] Bölünme      : Eğitim={train_count} ({train_count / total_count * 100:.1f}%), "
        f"Doğrulama={val_count} ({val_count / total_count * 100:.1f}%), "
        f"Test={test_count} ({test_count / total_count * 100:.1f}%)"
    )

    autotune = tf.data.AUTOTUNE

    # Eğitim boru hattı: yeniden boyutlandır -> önbellekle -> deterministik karıştır -> batch -> float32
    train_ds = (
        raw_train.map(_resize_to_uint8, num_parallel_calls=autotune)
        .cache()
        .shuffle(buffer_size=1000, seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .map(_cast_batch_to_float32, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    # Doğrulama boru hattı: karıştırma yok, deterministik değerlendirme
    val_ds = (
        raw_val.map(_resize_to_uint8, num_parallel_calls=autotune)
        .cache()
        .batch(BATCH_SIZE)
        .map(_cast_batch_to_float32, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    # Test boru hattı: modelin eğitim boyunca hiç görmediği veriler
    test_ds = (
        raw_test.map(_resize_to_uint8, num_parallel_calls=autotune)
        .cache()
        .batch(BATCH_SIZE)
        .map(_cast_batch_to_float32, num_parallel_calls=autotune)
        .prefetch(autotune)
    )

    return DatasetBundle(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        class_names=class_names,
        num_classes=num_classes,
        split_counts={
            "total": total_count,
            "train": train_count,
            "val": val_count,
            "test": test_count,
        },
        class_distributions={
            "train": train_dist,
            "val": val_dist,
            "test": test_dist,
        },
    )
