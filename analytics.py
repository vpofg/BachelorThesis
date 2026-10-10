import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import json
import os
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    matthews_corrcoef, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    precision_recall_fscore_support
)
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')


class Analytics:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.all_preds = []
        self.all_probs = []
        self.all_labels = []
        self.all_image_paths = []
        self.all_logits = []
        self.all_losses = []

    def collect_batch(self, logits, labels, image_paths, loss=None):
        with torch.no_grad():
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            logits_np = logits.cpu().numpy()

        self.all_probs.extend(probs)
        self.all_preds.extend(preds)
        self.all_labels.extend(labels.cpu().numpy())
        self.all_image_paths.extend(image_paths)
        self.all_logits.extend(logits_np)

        if loss is not None:
            self.all_losses.extend([loss] * len(labels))

    def compute_all_metrics(self) -> Dict:
        preds = np.array(self.all_preds)
        probs = np.array(self.all_probs)
        labels = np.array(self.all_labels)

        accuracy = accuracy_score(labels, preds)
        precision = precision_score(labels, preds, zero_division=0)
        recall = recall_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)

        roc_auc = roc_auc_score(labels, probs)
        pr_auc = average_precision_score(labels, probs)

        cm = confusion_matrix(labels, preds)
        tn, fp, fn, tp = cm.ravel()

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0

        mcc = matthews_corrcoef(labels, preds)

        fpr, tpr, thresholds = roc_curve(labels, probs)
        idx_95_tpr = np.argmin(np.abs(tpr - 0.95))
        fpr_at_95_tpr = fpr[idx_95_tpr]
        threshold_at_95_tpr = thresholds[idx_95_tpr]

        pred_confidences = np.max(np.array([1 - probs, probs]), axis=0)

        metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "specificity": float(specificity),
            "sensitivity": float(sensitivity),
            "matthews_corrcoef": float(mcc),
            "fpr_at_95_tpr": float(fpr_at_95_tpr),
            "threshold_at_95_tpr": float(threshold_at_95_tpr),
            "confusion_matrix": cm.tolist(),
            "mean_confidence": float(pred_confidences.mean()),
            "std_confidence": float(pred_confidences.std()),
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist(),
        }

        return metrics, cm, fpr, tpr, probs, preds, labels

    def export_predictions_csv(self) -> str:
        preds = np.array(self.all_preds)
        probs = np.array(self.all_probs)
        labels = np.array(self.all_labels)

        flags = []
        for pred, label in zip(preds, labels):
            if pred == 1 and label == 1:
                flags.append("TP")
            elif pred == 1 and label == 0:
                flags.append("FP")
            elif pred == 0 and label == 1:
                flags.append("FN")
            else:
                flags.append("TN")

        df = pd.DataFrame({
            "image_path": self.all_image_paths,
            "true_label": ["REAL" if l == 0 else "FAKE" for l in labels],
            "pred_label": ["REAL" if p == 0 else "FAKE" for p in preds],
            "pred_prob_fake": probs,
            "pred_prob_real": 1 - probs,
            "loss": self.all_losses if self.all_losses else [np.nan] * len(preds),
            "prediction_flag": flags,
            "confidence": np.maximum(probs, 1 - probs),
        })

        csv_path = os.path.join(self.output_dir, "predictions.csv")
        df.to_csv(csv_path, index=False)
        print(f"✓ Predictions exported: {csv_path}")

        return csv_path

    def export_metrics_json(self, metrics: Dict) -> str:
        json_metrics = {k: v for k, v in metrics.items()
                        if not isinstance(v, (list, np.ndarray))}

        json_path = os.path.join(self.output_dir, "metrics_summary.json")
        with open(json_path, "w") as f:
            json.dump(json_metrics, f, indent=2)

        print(f"✓ Metrics summary exported: {json_path}")
        return json_path

    def plot_training_curves(self, history: Dict) -> List[str]:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("⚠️ Matplotlib not available. Skipping plots.")
            return []

        paths = []
        epochs = range(1, len(history["train_loss"]) + 1)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, history["train_loss"], "o-", label="Train Loss", linewidth=2)
        ax.plot(epochs, history["val_loss"], "s-", label="Val Loss", linewidth=2)
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Loss", fontsize=12)
        ax.set_title("Training and Validation Loss", fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        loss_path = os.path.join(self.output_dir, "training_loss.png")
        plt.savefig(loss_path, dpi=300, bbox_inches="tight")
        plt.close()
        paths.append(loss_path)
        print(f"✓ Loss curve: {loss_path}")

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, history["train_acc"], "o-", label="Train Accuracy", linewidth=2)
        ax.plot(epochs, history["val_acc"], "s-", label="Val Accuracy", linewidth=2)
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Accuracy", fontsize=12)
        ax.set_title("Training and Validation Accuracy", fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        acc_path = os.path.join(self.output_dir, "training_accuracy.png")
        plt.savefig(acc_path, dpi=300, bbox_inches="tight")
        plt.close()
        paths.append(acc_path)
        print(f"✓ Accuracy curve: {acc_path}")

        history_df = pd.DataFrame(history)
        csv_path = os.path.join(self.output_dir, "training_history.csv")
        history_df.to_csv(csv_path, index=False)
        print(f"✓ Training history CSV: {csv_path}")

        return paths

    def plot_confusion_matrix(self, cm: np.ndarray) -> List[str]:
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
        except ImportError:
            print("⚠️ Matplotlib not available. Skipping confusion matrix.")
            return []

        paths = []

        fig, ax = plt.subplots(figsize=(8, 7))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["REAL", "FAKE"],
                    yticklabels=["REAL", "FAKE"],
                    cbar_kws={"label": "Count"}, ax=ax)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        ax.set_title("Confusion Matrix (Raw Counts)", fontsize=14, fontweight="bold")
        plt.tight_layout()

        cm_path = os.path.join(self.output_dir, "confusion_matrix_raw.png")
        plt.savefig(cm_path, dpi=300, bbox_inches="tight")
        plt.close()
        paths.append(cm_path)
        print(f"✓ Raw confusion matrix: {cm_path}")

        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        fig, ax = plt.subplots(figsize=(8, 7))
        sns.heatmap(cm_norm, annot=True, fmt=".3f", cmap="Blues",
                    xticklabels=["REAL", "FAKE"],
                    yticklabels=["REAL", "FAKE"],
                    cbar_kws={"label": "Proportion"}, ax=ax)
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        ax.set_title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
        plt.tight_layout()

        cm_norm_path = os.path.join(self.output_dir, "confusion_matrix_normalized.png")
        plt.savefig(cm_norm_path, dpi=300, bbox_inches="tight")
        plt.close()
        paths.append(cm_norm_path)
        print(f"✓ Normalized confusion matrix: {cm_norm_path}")

        cm_df = pd.DataFrame(cm,
                             index=["True REAL", "True FAKE"],
                             columns=["Pred REAL", "Pred FAKE"])
        cm_csv = os.path.join(self.output_dir, "confusion_matrix.csv")
        cm_df.to_csv(cm_csv)
        print(f"✓ Confusion matrix CSV: {cm_csv}")

        return paths

    def plot_roc_curve(self, fpr: np.ndarray, tpr: np.ndarray, metrics: Dict) -> List[str]:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("⚠️ Matplotlib not available. Skipping ROC curve.")
            return []

        paths = []
        roc_auc = metrics["roc_auc"]

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(fpr, tpr, linewidth=3, label=f"ViT (AUC = {roc_auc:.4f})", color="steelblue")
        ax.plot([0, 1], [0, 1], "k--", linewidth=2, label="Random Classifier")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curve - Test Set", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        roc_path = os.path.join(self.output_dir, "roc_curve.png")
        plt.savefig(roc_path, dpi=300, bbox_inches="tight")
        plt.close()
        paths.append(roc_path)
        print(f"✓ ROC curve: {roc_path}")

        roc_df = pd.DataFrame({
            "fpr": fpr,
            "tpr": tpr,
            "threshold": metrics.get("thresholds", [])[:len(fpr)]
        })
        roc_csv = os.path.join(self.output_dir, "roc_curve.csv")
        roc_df.to_csv(roc_csv, index=False)
        print(f"✓ ROC data CSV: {roc_csv}")

        return paths

    def plot_pr_curve(self, preds: np.ndarray, labels: np.ndarray, metrics: Dict) -> List[str]:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return []

        paths = []
        pr_auc = metrics.get("pr_auc", 0)

        precision, recall, _ = precision_recall_curve(labels, preds)

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(recall, precision, linewidth=3, label=f"ViT (AUC = {pr_auc:.4f})", color="coral")
        ax.set_xlabel("Recall", fontsize=12)
        ax.set_ylabel("Precision", fontsize=12)
        ax.set_title("Precision-Recall Curve - Test Set", fontsize=14, fontweight="bold")
        ax.legend(loc="best", fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        plt.tight_layout()

        pr_path = os.path.join(self.output_dir, "pr_curve.png")
        plt.savefig(pr_path, dpi=300, bbox_inches="tight")
        plt.close()
        paths.append(pr_path)
        print(f"✓ P-R curve: {pr_path}")

        pr_df = pd.DataFrame({
            "recall": recall,
            "precision": precision,
        })
        pr_csv = os.path.join(self.output_dir, "pr_curve.csv")
        pr_df.to_csv(pr_csv, index=False)
        print(f"✓ P-R data CSV: {pr_csv}")

        return paths

    def plot_confidence_distribution(self, probs: np.ndarray) -> List[str]:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return []

        paths = []
        confidences = np.maximum(probs, 1 - probs)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(confidences, bins=50, edgecolor="black", alpha=0.7, color="steelblue")
        ax.axvline(confidences.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean={confidences.mean():.3f}")
        ax.axvline(np.median(confidences), color="green", linestyle="--", linewidth=2, label=f"Median={np.median(confidences):.3f}")
        ax.set_xlabel("Confidence", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.set_title("Model Confidence Distribution", fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3, axis="y")
        plt.tight_layout()

        conf_path = os.path.join(self.output_dir, "confidence_distribution.png")
        plt.savefig(conf_path, dpi=300, bbox_inches="tight")
        plt.close()
        paths.append(conf_path)
        print(f"✓ Confidence distribution: {conf_path}")

        return paths

    def export_per_class_metrics(self, labels: np.ndarray, preds: np.ndarray) -> str:
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, labels=[0, 1], zero_division=0
        )

        df = pd.DataFrame({
            "class": ["REAL", "FAKE"],
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        })

        csv_path = os.path.join(self.output_dir, "per_class_metrics.csv")
        df.to_csv(csv_path, index=False)
        print(f"✓ Per-class metrics: {csv_path}")

        return csv_path
