"""Test seti değerlendirmesi, metrik hesaplama ve örnek tahmin seçimi."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.config import (
    METRICS_JSON_PATH,
    NUM_CORRECT_SAMPLES,
    NUM_INCORRECT_SAMPLES,
    SEED,
)


@dataclass
class SamplePrediction:
    """Görselleştirme ve hata analizi için seçilmiş tek bir test örneği."""

    test_index: int
    image: np.ndarray
    true_label: int
    pred_label: int
    true_class: str
    pred_class: str
    confidence: float
    true_class_prob: float
    is_correct: bool


@dataclass
class EvaluationResult:
    """Test değerlendirmesinden elde edilen tüm metrikler ve seçilmiş örnekler."""

    test_loss: float
    test_accuracy: float
    y_true: np.ndarray
    y_pred: np.ndarray
    y_probs: np.ndarray
    confusion_mat: np.ndarray
    classification_rep_dict: dict[str, object]
    classification_rep_text: str
    selected_samples: list[SamplePrediction]
    total_correct: int
    total_incorrect: int
    top_confusions: list[dict[str, object]]


def _select_diverse_samples(
    indices: list[int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    count: int,
    rng: np.random.Generator,
    prefer_distinct_pairs: bool = False,
) -> list[int]:
    """Deterministik olarak farklı sınıfları/karışıklık çiftlerini temsil eden örnekleri seçer."""
    if len(indices) <= count:
        return list(indices)

    shuffled = list(indices)
    rng.shuffle(shuffled)

    selected: list[int] = []
    seen_keys: set[tuple[int, ...]] = set()

    # İlk geçişte farklı sınıflardan / farklı hata çiftlerinden örnek seç
    for idx in shuffled:
        key = (int(y_true[idx]), int(y_pred[idx])) if prefer_distinct_pairs else (int(y_true[idx]),)
        if key not in seen_keys:
            selected.append(idx)
            seen_keys.add(key)
            if len(selected) == count:
                return selected

    # Gerekirse kalanları doldur
    for idx in shuffled:
        if idx not in selected:
            selected.append(idx)
            if len(selected) == count:
                break

    return selected


def evaluate_on_test_set(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: list[str],
) -> EvaluationResult:
    """Modeli daha önce hiç görmediği test seti üzerinde değerlendirir.

    Args:
        model: Eğitilmiş Keras modeli.
        test_ds: Test veri kümesi.
        class_names: Sınıf isimlerinin sıralı listesi.

    Returns:
        Test metrikleri, karışıklık matrisi ve seçilen 6 tahmin örneğini içeren EvaluationResult.
    """
    print("\n[DEĞERLENDİRME] Model test seti üzerinde değerlendiriliyor...")
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

    images_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for batch_images, batch_labels in test_ds:
        images_list.append(batch_images.numpy())
        labels_list.append(batch_labels.numpy())

    all_images = np.concatenate(images_list, axis=0)
    y_true = np.concatenate(labels_list, axis=0).astype(np.int64)

    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1).astype(np.int64)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
    )

    correct_indices = np.where(y_true == y_pred)[0].tolist()
    incorrect_indices = np.where(y_true != y_pred)[0].tolist()

    rng = np.random.default_rng(SEED)
    chosen_correct = _select_diverse_samples(
        correct_indices, y_true, y_pred, NUM_CORRECT_SAMPLES, rng, prefer_distinct_pairs=False
    )
    chosen_incorrect = _select_diverse_samples(
        incorrect_indices, y_true, y_pred, NUM_INCORRECT_SAMPLES, rng, prefer_distinct_pairs=True
    )

    selected_samples: list[SamplePrediction] = []
    for idx in chosen_correct + chosen_incorrect:
        t_idx = int(y_true[idx])
        p_idx = int(y_pred[idx])
        selected_samples.append(
            SamplePrediction(
                test_index=int(idx),
                image=np.clip(all_images[idx], 0, 255).astype(np.uint8),
                true_label=t_idx,
                pred_label=p_idx,
                true_class=class_names[t_idx],
                pred_class=class_names[p_idx],
                confidence=float(y_probs[idx, p_idx] * 100.0),
                true_class_prob=float(y_probs[idx, t_idx] * 100.0),
                is_correct=(t_idx == p_idx),
            )
        )

    # En sık karıştırılan sınıf çiftlerini çıkar
    confusion_pairs: list[dict[str, object]] = []
    for i, true_name in enumerate(class_names):
        for j, pred_name in enumerate(class_names):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append(
                    {
                        "true_class": true_name,
                        "pred_class": pred_name,
                        "count": int(cm[i, j]),
                    }
                )
    confusion_pairs.sort(key=lambda item: int(item["count"]), reverse=True)

    print("\n" + "=" * 70)
    print(f"TEST KAYBI (Loss)       : {test_loss:.4f}")
    print(f"TEST DOĞRULUĞU (Acc)    : {test_accuracy * 100:.2f}% ({len(correct_indices)}/{len(y_true)})")
    print(f"YANLIŞ TAHMİN SAYISI    : {len(incorrect_indices)}")
    print("=" * 70)
    print("\nSınıflandırma Raporu (Classification Report):")
    print(report_text)

    return EvaluationResult(
        test_loss=float(test_loss),
        test_accuracy=float(test_accuracy),
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        confusion_mat=cm,
        classification_rep_dict=report_dict,
        classification_rep_text=report_text,
        selected_samples=selected_samples,
        total_correct=len(correct_indices),
        total_incorrect=len(incorrect_indices),
        top_confusions=confusion_pairs[:10],
    )


def save_metrics_summary(
    env_info: dict[str, object],
    split_counts: dict[str, int],
    class_distributions: dict[str, dict[str, int]],
    class_names: list[str],
    history_dict: dict[str, list[float]],
    eval_result: EvaluationResult,
    output_path: Path = METRICS_JSON_PATH,
) -> None:
    """Raporlama ve tekrarlanabilirlik için tüm eğitim ve test metriklerini JSON olarak kaydeder."""
    serializable_samples = []
    for sample in eval_result.selected_samples:
        item = asdict(sample)
        item.pop("image", None)
        serializable_samples.append(item)

    payload = {
        "environment": env_info,
        "dataset": {
            "class_names": class_names,
            "split_counts": split_counts,
            "class_distributions": class_distributions,
        },
        "training_history": {
            k: [float(v) for v in vals] for k, vals in history_dict.items()
        },
        "test_evaluation": {
            "test_loss": eval_result.test_loss,
            "test_accuracy": eval_result.test_accuracy,
            "test_accuracy_percent": round(eval_result.test_accuracy * 100.0, 2),
            "total_samples": int(len(eval_result.y_true)),
            "total_correct": eval_result.total_correct,
            "total_incorrect": eval_result.total_incorrect,
            "confusion_matrix": eval_result.confusion_mat.tolist(),
            "classification_report": eval_result.classification_rep_dict,
            "top_confusions": eval_result.top_confusions,
            "selected_6_samples": serializable_samples,
        },
    }

    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[KAYIT] Ayrıntılı metrik özeti '{output_path.name}' dosyasına kaydedildi.")
