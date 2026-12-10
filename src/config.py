"""Proje genel ayarları, tekrarlanabilirlik ve donanım (GPU/CPU) yapılandırması."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# Tekrarlanabilirlik için sabit tohum (seed) değeri
SEED: int = 42

# Veri seti ve model hiperparametreleri
DATASET_NAME: str = "tf_flowers"
IMG_SIZE: tuple[int, int] = (224, 224)
IMG_SHAPE: tuple[int, int, int] = (224, 224, 3)
BATCH_SIZE: int = 32
EPOCHS: int = 10
LEARNING_RATE: float = 1e-3
DROPOUT_RATE: float = 0.3

# Karşılaştırılacak hazır modeller (Transfer Learning omurgaları)
MODEL_SPECS: list[dict[str, str]] = [
    {
        "key": "mobilenetv2",
        "display_name": "MobileNetV2",
        "filename": "mobilenetv2_flower_classifier.keras",
    },
    {
        "key": "efficientnetv2b0",
        "display_name": "EfficientNetV2B0",
        "filename": "efficientnetv2b0_flower_classifier.keras",
    },
]

# Veri bölünme oranları (%70 eğitim, %15 doğrulama, %15 test)
TRAIN_SPLIT: str = "train[:70%]"
VAL_SPLIT: str = "train[70%:85%]"
TEST_SPLIT: str = "train[85%:]"

# Tahmin görselleştirme örnek sayıları
NUM_CORRECT_SAMPLES: int = 4
NUM_INCORRECT_SAMPLES: int = 2

# Proje dizini ve çıktı dosyası yolları
PROJECT_DIR: Path = Path(__file__).resolve().parent.parent
CACHE_DIR: Path = PROJECT_DIR / ".cache"
BEST_MODEL_PATH: Path = PROJECT_DIR / "flower_classifier.keras"
TRAINING_PLOT_PATH: Path = PROJECT_DIR / "egitim_sonucu.png"
COMPARISON_PLOT_PATH: Path = PROJECT_DIR / "model_karsilastirma.png"
PREDICTIONS_PLOT_PATH: Path = PROJECT_DIR / "tahmin_ornekleri.png"
CONFUSION_MATRIX_PATH: Path = PROJECT_DIR / "karisiklik_matrisi.png"
METRICS_JSON_PATH: Path = PROJECT_DIR / "sonuc_ozeti.json"
TFDS_DATA_DIR: Path = PROJECT_DIR / "data"

# Önbellek dizinlerini proje içinde güvenli ve yazılabilir alanlara yönlendir
for _subdir in ("matplotlib", "keras", "nv"):
    (CACHE_DIR / _subdir).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("KERAS_HOME", str(CACHE_DIR / "keras"))
os.environ.setdefault("CUDA_CACHE_PATH", str(CACHE_DIR / "nv"))

# İngilizce sınıf adlarının Türkçe karşılıkları (görselleştirme ve raporlama için)
CLASS_NAMES_TR: dict[str, str] = {
    "daisy": "Papatya (daisy)",
    "dandelion": "Karahindiba (dandelion)",
    "roses": "Gül (roses)",
    "sunflowers": "Ayçiçeği (sunflowers)",
    "tulips": "Lale (tulips)",
}


def reset_seeds(seed: int = SEED) -> None:
    """Her model eğitimi öncesi rastgelelik tohumlarını sabitler."""
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def setup_environment(seed: int = SEED) -> dict[str, object]:
    """Rastgelelik tohumlarını sabitler ve varsa NVIDIA GPU'yu otomatik yapılandırır.

    Args:
        seed: Tekrarlanabilirlik için kullanılacak sabit tohum değeri.

    Returns:
        Donanım ve TensorFlow sürüm bilgilerini içeren sözlük.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import tensorflow as tf

    reset_seeds(seed)

    gpus = tf.config.list_physical_devices("GPU")
    gpu_names: list[str] = []

    if gpus:
        for gpu in gpus:
            try:
                # Bellek taşmasını önlemek için dinamik VRAM tahsisini etkinleştir
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as exc:
                print(f"[UYARI] GPU memory growth ayarlanamadı: {exc}")
            details = tf.config.experimental.get_device_details(gpu)
            gpu_names.append(details.get("device_name", gpu.name))
        device_info = f"GPU aktif ({len(gpus)} adet): {', '.join(gpu_names)}"
    else:
        device_info = "GPU algılanmadı; eğitim CPU üzerinde çalışacak."

    print("=" * 72)
    print(f"TensorFlow Sürümü : {tf.__version__}")
    print(f"Sabit Seed        : {seed}")
    print(f"Donanım Durumu    : {device_info}")
    print("=" * 72)

    return {
        "tensorflow_version": tf.__version__,
        "seed": seed,
        "gpu_available": bool(gpus),
        "gpu_names": gpu_names,
        "device_summary": device_info,
    }
