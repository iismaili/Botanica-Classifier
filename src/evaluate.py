"""Test seti değerlendirmesi, çoklu model karşılaştırması ve örnek tahmin seçimi."""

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
    """Tek bir modelin test değerlendirmesinden elde edilen tüm metrikler."""

    model_key: str
    display_name: str
    model_path: str
    model_size_mb: float
    param_counts: dict[str, int]
    train_seconds: float
    best_val_epoch: int
    best_val_accuracy: float
    history: dict[str, list[float]]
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

    for idx in shuffled:
        key = (int(y_true[idx]), int(y_pred[idx])) if prefer_distinct_pairs else (int(y_true[idx]),)
        if key not in seen_keys:
            selected.append(idx)
            seen_keys.add(key)
            if len(selected) == count:
                return selected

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
    model_key: str,
    display_name: str,
    save_path: Path,
    param_counts: dict[str, int],
    history: dict[str, list[float]],
    train_seconds: float,
) -> EvaluationResult:
    """Modeli daha önce hiç görmediği test seti üzerinde değerlendirir."""
    print(f"\n[DEĞERLENDİRME] {display_name} modeli test seti üzerinde değerlendiriliyor...")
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

    val_accs = history["val_accuracy"]
    best_val_epoch = int(np.argmax(val_accs)) + 1
    best_val_accuracy = float(max(val_accs))
    model_size_mb = round(save_path.stat().st_size / (1024 * 1024), 2) if save_path.exists() else 0.0

    print("\n" + "=" * 72)
    print(f"MODEL                   : {display_name} ({save_path.name}, {model_size_mb:.2f} MB)")
    print(f"EN İYİ DOĞRULAMA (Val)  : {best_val_accuracy * 100:.2f}% (Epoch {best_val_epoch})")
    print(f"TEST KAYBI (Loss)       : {test_loss:.4f}")
    print(f"TEST DOĞRULUĞU (Acc)    : {test_accuracy * 100:.2f}% ({len(correct_indices)}/{len(y_true)})")
    print(f"YANLIŞ TAHMİN SAYISI    : {len(incorrect_indices)}")
    print("=" * 72)
    print(report_text)

    return EvaluationResult(
        model_key=model_key,
        display_name=display_name,
        model_path=save_path.name,
        model_size_mb=model_size_mb,
        param_counts=param_counts,
        train_seconds=round(train_seconds, 2),
        best_val_epoch=best_val_epoch,
        best_val_accuracy=best_val_accuracy,
        history=history,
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


def save_comparison_metrics_summary(
    env_info: dict[str, object],
    split_counts: dict[str, int],
    class_distributions: dict[str, dict[str, int]],
    class_names: list[str],
    results: list[EvaluationResult],
    best_result: EvaluationResult,
    output_path: Path = METRICS_JSON_PATH,
) -> None:
    """Tüm modellerin eğitim, test ve karşılaştırma metriklerini JSON olarak kaydeder."""
    models_payload: dict[str, object] = {}

    for res in results:
        serializable_samples = []
        for sample in res.selected_samples:
            item = asdict(sample)
            item.pop("image", None)
            serializable_samples.append(item)

        models_payload[res.model_key] = {
            "display_name": res.display_name,
            "model_file": res.model_path,
            "model_size_mb": res.model_size_mb,
            "parameters": res.param_counts,
            "train_seconds": res.train_seconds,
            "best_val_epoch": res.best_val_epoch,
            "best_val_accuracy": res.best_val_accuracy,
            "best_val_accuracy_percent": round(res.best_val_accuracy * 100.0, 2),
            "training_history": res.history,
            "test_evaluation": {
                "test_loss": res.test_loss,
                "test_accuracy": res.test_accuracy,
                "test_accuracy_percent": round(res.test_accuracy * 100.0, 2),
                "total_samples": int(len(res.y_true)),
                "total_correct": res.total_correct,
                "total_incorrect": res.total_incorrect,
                "confusion_matrix": res.confusion_mat.tolist(),
                "classification_report": res.classification_rep_dict,
                "top_confusions": res.top_confusions,
                "selected_6_samples": serializable_samples,
            },
        }

    payload = {
        "environment": env_info,
        "dataset": {
            "class_names": class_names,
            "split_counts": split_counts,
            "class_distributions": class_distributions,
        },
        "best_model": {
            "key": best_result.model_key,
            "display_name": best_result.display_name,
            "test_accuracy_percent": round(best_result.test_accuracy * 100.0, 2),
            "macro_f1": round(float(best_result.classification_rep_dict["macro avg"]["f1-score"]), 4),
            "saved_as": "flower_classifier.keras",
        },
        "models": models_payload,
    }

    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[KAYIT] Karşılaştırmalı metrik özeti '{output_path.name}' dosyasına kaydedildi.")
