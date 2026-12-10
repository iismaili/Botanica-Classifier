"""İki modelin eğitim eğrileri, karşılaştırma grafikleri, karışıklık matrisleri ve tahmin tablosu."""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Başsız (headless) Linux terminallerinde hata vermemesi için Agg arka ucunu seç
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    CLASS_NAMES_TR,
    COMPARISON_PLOT_PATH,
    CONFUSION_MATRIX_PATH,
    PREDICTIONS_PLOT_PATH,
    TRAINING_PLOT_PATH,
)
from src.evaluate import EvaluationResult


def plot_training_history_comparison(
    results: list[EvaluationResult],
    output_path: Path = TRAINING_PLOT_PATH,
) -> None:
    """Her iki modelin eğitim ve doğrulama doğruluk/kayıp eğrilerini yan yana çizer."""
    plt.style.use("seaborn-v0_8-whitegrid")
    n_models = len(results)
    fig, axes = plt.subplots(n_models, 2, figsize=(14.5, 5.2 * n_models), dpi=300)
    if n_models == 1:
        axes = np.expand_dims(axes, axis=0)

    palette = [("#1f77b4", "#ff7f0e"), ("#00897b", "#8e24aa")]

    for row_idx, res in enumerate(results):
        acc = res.history["accuracy"]
        val_acc = res.history["val_accuracy"]
        loss = res.history["loss"]
        val_loss = res.history["val_loss"]
        epochs_range = list(range(1, len(acc) + 1))

        c_train, c_val = palette[row_idx % len(palette)]
        ax_acc, ax_loss = axes[row_idx, 0], axes[row_idx, 1]

        # Sol sütun: Doğruluk
        ax_acc.plot(
            epochs_range, acc, marker="o", linewidth=2.2, color=c_train, label="Eğitim Doğruluğu"
        )
        ax_acc.plot(
            epochs_range,
            val_acc,
            marker="s",
            linewidth=2.2,
            color=c_val,
            label="Doğrulama Doğruluğu",
        )
        ax_acc.scatter([res.best_val_epoch], [res.best_val_accuracy], color="#2e7d32", s=95, zorder=5)
        ax_acc.annotate(
            f"En İyi: %{res.best_val_accuracy * 100:.2f} (Ep. {res.best_val_epoch})",
            xy=(res.best_val_epoch, res.best_val_accuracy),
            xytext=(0, -26),
            textcoords="offset points",
            ha="center",
            fontsize=9.3,
            fontweight="bold",
            color="#1b5e20",
            bbox={"boxstyle": "round,pad=0.3", "fc": "#e8f5e9", "ec": "#2e7d32", "lw": 1},
        )
        ax_acc.set_title(
            f"{res.display_name} — Doğruluk (Test: %{res.test_accuracy * 100:.2f})",
            fontsize=12.5,
            fontweight="bold",
            pad=10,
        )
        ax_acc.set_xlabel("Epoch", fontsize=10.5)
        ax_acc.set_ylabel("Doğruluk (Accuracy)", fontsize=10.5)
        ax_acc.set_xticks(epochs_range)
        ax_acc.set_ylim(0.50, 1.02)
        ax_acc.legend(loc="lower right", frameon=True)

        # Sağ sütun: Kayıp
        ax_loss.plot(
            epochs_range, loss, marker="o", linewidth=2.2, color=c_train, label="Eğitim Kaybı"
        )
        ax_loss.plot(
            epochs_range,
            val_loss,
            marker="s",
            linewidth=2.2,
            color="#d62728",
            label="Doğrulama Kaybı",
        )
        ax_loss.set_title(
            f"{res.display_name} — Kayıp (Test Loss: {res.test_loss:.4f})",
            fontsize=12.5,
            fontweight="bold",
            pad=10,
        )
        ax_loss.set_xlabel("Epoch", fontsize=10.5)
        ax_loss.set_ylabel("Kayıp (Sparse Categorical Crossentropy)", fontsize=10.5)
        ax_loss.set_xticks(epochs_range)
        ax_loss.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Transfer Learning Modelleri Eğitim Performansı Karşılaştırması (tf_flowers)",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[GÖRSEL] Eğitim karşılaştırma grafiği '{output_path.name}' olarak kaydedildi.")


def plot_model_comparison_bars(
    results: list[EvaluationResult],
    class_names: list[str],
    output_path: Path = COMPARISON_PLOT_PATH,
) -> None:
    """Genel test metrikleri ve sınıf bazlı F1 skorlarını iki model için karşılaştırır."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=300)
    colors = ["#1f77b4", "#00897b"]

    # Sol panel: Genel metrikler (%)
    metric_labels = ["Doğrulama\nDoğruluğu", "Test\nDoğruluğu", "Makro\nKesinlik", "Makro\nDuyarlılık", "Makro\nF1-Skoru"]
    x_metrics = np.arange(len(metric_labels))
    bar_w = 0.36

    for idx, res in enumerate(results):
        macro = res.classification_rep_dict["macro avg"]
        values = [
            res.best_val_accuracy * 100.0,
            res.test_accuracy * 100.0,
            float(macro["precision"]) * 100.0,
            float(macro["recall"]) * 100.0,
            float(macro["f1-score"]) * 100.0,
        ]
        offset = (idx - (len(results) - 1) / 2.0) * bar_w
        bars = axes[0].bar(
            x_metrics + offset,
            values,
            width=bar_w,
            color=colors[idx % len(colors)],
            label=f"{res.display_name} ({res.param_counts['total'] / 1e6:.2f}M param)",
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, values):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.45,
                f"%{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )

    axes[0].set_title("Genel Test ve Doğrulama Metrikleri Karşılaştırması", fontsize=12.5, fontweight="bold", pad=12)
    axes[0].set_ylabel("Skor (%)", fontsize=11)
    axes[0].set_xticks(x_metrics)
    axes[0].set_xticklabels(metric_labels, fontsize=9.8)
    axes[0].set_ylim(75, 100)
    axes[0].legend(loc="lower right", frameon=True)

    # Sağ panel: Sınıf bazlı F1-skorları (%)
    class_labels_tr = [CLASS_NAMES_TR.get(c, c).replace(" (", "\n(") for c in class_names]
    x_classes = np.arange(len(class_names))

    for idx, res in enumerate(results):
        f1_vals = [float(res.classification_rep_dict[c]["f1-score"]) * 100.0 for c in class_names]
        offset = (idx - (len(results) - 1) / 2.0) * bar_w
        bars = axes[1].bar(
            x_classes + offset,
            f1_vals,
            width=bar_w,
            color=colors[idx % len(colors)],
            label=res.display_name,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, f1_vals):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.45,
                f"%{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )

    axes[1].set_title("Sınıf Bazlı Test F1-Skoru Karşılaştırması", fontsize=12.5, fontweight="bold", pad=12)
    axes[1].set_ylabel("F1-Skoru (%)", fontsize=11)
    axes[1].set_xticks(x_classes)
    axes[1].set_xticklabels(class_labels_tr, fontsize=9.5)
    axes[1].set_ylim(75, 100)
    axes[1].legend(loc="lower right", frameon=True)

    fig.suptitle(
        "MobileNetV2 vs EfficientNetV2B0 — Test Seti Performans Karşılaştırması (550 Örnek)",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[GÖRSEL] Model karşılaştırma grafiği '{output_path.name}' olarak kaydedildi.")


def plot_prediction_examples(
    result: EvaluationResult,
    output_path: Path = PREDICTIONS_PLOT_PATH,
) -> None:
    """En iyi modelin 4 doğru ve 2 yanlış test tahminini 2x3'lük görsel tablo olarak kaydeder."""
    samples = result.selected_samples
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

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(accent_color)
            spine.set_linewidth(3.0)

    fig.suptitle(
        f"En İyi Model ({result.display_name}) Test Seti Tahmin Örnekleri ve Hata Analizi "
        f"(4 Doğru, 2 Yanlış | Test Doğruluğu: %{result.test_accuracy * 100:.2f})",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.03, wspace=0.14, hspace=0.36)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[GÖRSEL] Tahmin örnekleri tablosu '{output_path.name}' olarak kaydedildi.")


def plot_confusion_matrices_comparison(
    results: list[EvaluationResult],
    class_names: list[str],
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> None:
    """Her iki modelin karışıklık matrislerini yan yana yüksek çözünürlüklü PNG olarak kaydeder."""
    labels_tr = [CLASS_NAMES_TR.get(name, name) for name in class_names]
    n_models = len(results)

    fig, axes = plt.subplots(1, n_models, figsize=(8.2 * n_models, 7.2), dpi=300)
    if n_models == 1:
        axes = [axes]

    cmaps = ["Blues", "Greens"]
    for idx, (ax, res) in enumerate(zip(axes, results)):
        cm = res.confusion_mat
        im = ax.imshow(cm, interpolation="nearest", cmap=cmaps[idx % len(cmaps)])
        ax.grid(False)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Örnek Sayısı", fontsize=9.5)

        ax.set(
            xticks=np.arange(len(labels_tr)),
            yticks=np.arange(len(labels_tr)),
            xticklabels=labels_tr,
            yticklabels=labels_tr,
            ylabel="Gerçek Sınıf",
            xlabel="Tahmin Edilen Sınıf",
            title=(
                f"{res.display_name} Karışıklık Matrisi\n"
                f"(Doğruluk: %{res.test_accuracy * 100:.2f} | Hata: {res.total_incorrect}/550)"
            ),
        )
        ax.title.set_fontsize(12.2)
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
                    fontsize=10.8,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black",
                )

    fig.suptitle(
        "Test Seti Karışıklık Matrisleri Karşılaştırması (MobileNetV2 vs EfficientNetV2B0)",
        fontsize=14.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[GÖRSEL] Karışıklık matrisleri '{output_path.name}' olarak kaydedildi.")
