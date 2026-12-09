"""Eğitim eğrileri, 2x3 tahmin tablosu ve karışıklık matrisi görselleştirmeleri."""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Başsız (headless) Linux terminallerinde hata vermemesi için Agg arka ucunu seç
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    CLASS_NAMES_TR,
    CONFUSION_MATRIX_PATH,
    PREDICTIONS_PLOT_PATH,
    TRAINING_PLOT_PATH,
)
from src.evaluate import SamplePrediction


def plot_training_history(
    history_dict: dict[str, list[float]],
    output_path: Path = TRAINING_PLOT_PATH,
) -> None:
    """Eğitim ve doğrulama doğruluk/kayıp grafiklerini yüksek çözünürlüklü PNG olarak kaydeder."""
    acc = history_dict["accuracy"]
    val_acc = history_dict["val_accuracy"]
    loss = history_dict["loss"]
    val_loss = history_dict["val_loss"]
    epochs_range = list(range(1, len(acc) + 1))

    best_epoch = int(np.argmax(val_acc)) + 1
    best_val_acc = max(val_acc)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Sol grafik: Doğruluk (Accuracy)
    axes[0].plot(
        epochs_range, acc, marker="o", linewidth=2.2, color="#1f77b4", label="Eğitim Doğruluğu"
    )
    axes[0].plot(
        epochs_range,
        val_acc,
        marker="s",
        linewidth=2.2,
        color="#ff7f0e",
        label="Doğrulama Doğruluğu",
    )
    axes[0].scatter([best_epoch], [best_val_acc], color="#2ca02c", s=90, zorder=5)
    axes[0].annotate(
        f"En İyi: %{best_val_acc * 100:.2f} (Ep. {best_epoch})",
        xy=(best_epoch, best_val_acc),
        xytext=(0, -24),
        textcoords="offset points",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1b5e20",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#e8f5e9", "ec": "#2ca02c", "lw": 1},
    )
    axes[0].set_title("Eğitim ve Doğrulama Doğruluğu", fontsize=13, fontweight="bold", pad=12)
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Doğruluk (Accuracy)", fontsize=11)
    axes[0].set_xticks(epochs_range)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend(loc="lower right", frameon=True)

    # Sağ grafik: Kayıp (Loss)
    axes[1].plot(
        epochs_range, loss, marker="o", linewidth=2.2, color="#1f77b4", label="Eğitim Kaybı"
    )
    axes[1].plot(
        epochs_range,
        val_loss,
        marker="s",
        linewidth=2.2,
        color="#d62728",
        label="Doğrulama Kaybı",
    )
    axes[1].set_title("Eğitim ve Doğrulama Kaybı", fontsize=13, fontweight="bold", pad=12)
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Kayıp (Sparse Categorical Crossentropy)", fontsize=11)
    axes[1].set_xticks(epochs_range)
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle(
        "MobileNetV2 Transfer Learning Eğitim Performansı (tf_flowers)",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[GÖRSEL] Eğitim grafiği '{output_path.name}' olarak kaydedildi.")


def plot_prediction_examples(
    samples: list[SamplePrediction],
    test_accuracy: float,
    output_path: Path = PREDICTIONS_PLOT_PATH,
) -> None:
    """4 doğru ve 2 yanlış test tahminini 2x3'lük görsel tablo olarak kaydeder."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 11.8), dpi=300)
    axes_flat = axes.flatten()

    for idx, ax in enumerate(axes_flat):
        if idx >= len(samples):
            ax.axis("off")
            continue

        sample = samples[idx]
        ax.imshow(sample.image)
        ax.grid(False)

        true_tr = CLASS_NAMES_TR.get(sample.true_class, sample.true_class)
        pred_tr = CLASS_NAMES_TR.get(sample.pred_class, sample.pred_class)
        status_text = "DOĞRU" if sample.is_correct else "YANLIŞ"
        accent_color = "#1b7a2f" if sample.is_correct else "#c62828"
        bg_color = "#e8f5e9" if sample.is_correct else "#ffebee"

        title = (
            f"Örnek #{idx + 1} (Test İndeksi: {sample.test_index}) — [{status_text}]\n"
            f"Gerçek: {true_tr}\n"
            f"Tahmin: {pred_tr} | Güven: %{sample.confidence:.1f}"
        )
        ax.set_title(
            title,
            fontsize=10.2,
            fontweight="bold",
            color=accent_color,
            pad=12,
            bbox={"boxstyle": "round,pad=0.35", "fc": bg_color, "ec": accent_color, "lw": 1.3},
        )

        # Görsel çerçevesini doğru/yanlış durumuna göre renklendir
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(accent_color)
            spine.set_linewidth(3.0)

    fig.suptitle(
        f"Test Seti Tahmin Örnekleri ve Hata Analizi (4 Doğru, 2 Yanlış | Test Doğruluğu: %{test_accuracy * 100:.2f})",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.03, wspace=0.14, hspace=0.36)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[GÖRSEL] Tahmin örnekleri tablosu '{output_path.name}' olarak kaydedildi.")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> None:
    """Test seti karışıklık matrisini (Confusion Matrix) yüksek çözünürlüklü PNG olarak kaydeder."""
    labels_tr = [CLASS_NAMES_TR.get(name, name) for name in class_names]

    fig, ax = plt.subplots(figsize=(8.5, 7), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Örnek Sayısı", fontsize=10)

    ax.set(
        xticks=np.arange(len(labels_tr)),
        yticks=np.arange(len(labels_tr)),
        xticklabels=labels_tr,
        yticklabels=labels_tr,
        ylabel="Gerçek Sınıf",
        xlabel="Tahmin Edilen Sınıf",
        title="Test Seti Karışıklık Matrisi (Confusion Matrix)",
    )
    ax.title.set_fontsize(13)
    ax.title.set_fontweight("bold")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[GÖRSEL] Karışıklık matrisi '{output_path.name}' olarak kaydedildi.")
