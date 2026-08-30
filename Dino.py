from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_DATA_ROOT = Path("Split_Aitex")
DEFAULT_MODEL_NAME = "dinov2_vits14"
DEFAULT_ARTIFACT_PATH = Path("artifacts/dino_mahalanobis.pt")


@dataclass
class DetectorBundle:
    backbone: str
    pca_mean: list[float]
    pca_components: list[list[float]]
    feature_mean: list[float]
    inv_cov: list[list[float]]
    threshold: float
    train_score_mean: float
    train_score_std: float


def iter_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def load_dinov2(backbone: str, device: torch.device) -> torch.nn.Module:
    try:
        model = torch.hub.load("facebookresearch/dinov2", backbone)
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        raise RuntimeError(
            f"Failed to load {backbone} via torch.hub. "
            "Make sure the machine has internet access the first time you run it."
        ) from exc

    model.eval().to(device)
    return model


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    image_paths: Iterable[Path],
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[np.ndarray, list[Path]]:
    paths = list(image_paths)
    if not paths:
        return np.empty((0, 0), dtype=np.float32), []

    features: list[np.ndarray] = []
    batch: list[torch.Tensor] = []
    batch_paths: list[Path] = []

    def flush() -> None:
        if not batch:
            return
        images = torch.stack(batch, dim=0).to(device)
        outputs = model.forward_features(images)
        cls = outputs["x_norm_clstoken"]
        patch = outputs["x_norm_patchtokens"].mean(dim=1)
        combined = torch.cat([cls, patch], dim=1)
        features.append(combined.detach().cpu().to(torch.float32).numpy())
        batch.clear()
        batch_paths.clear()

    for path in paths:
        batch.append(transform(load_image(path)))
        batch_paths.append(path)
        if len(batch) >= batch_size:
            flush()

    flush()
    return np.concatenate(features, axis=0), paths


def fit_pca(x: np.ndarray, variance_keep: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    centered = x - mean
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    explained = (s**2) / max(1, (x.shape[0] - 1))
    cumulative = np.cumsum(explained) / explained.sum()
    n_components = int(np.searchsorted(cumulative, variance_keep) + 1)
    n_components = max(1, min(n_components, vt.shape[0]))
    components = vt[:n_components]
    return mean.squeeze(0), components


def apply_pca(x: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (x - mean) @ components.T


def fit_mahalanobis(x: np.ndarray, regularization: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    centered = x - mean
    cov = np.cov(centered, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    cov = cov + regularization * np.eye(cov.shape[0], dtype=cov.dtype)
    inv_cov = np.linalg.pinv(cov)
    return mean, inv_cov


def mahalanobis_scores(x: np.ndarray, mean: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    centered = x - mean
    return np.einsum("bi,ij,bj->b", centered, inv_cov, centered)


def pick_threshold(scores: np.ndarray, percentile: float = 99.0) -> float:
    return float(np.percentile(scores, percentile))


def save_bundle(path: Path, bundle: DetectorBundle) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(bundle)
    torch.save(payload, path)


def load_bundle(path: Path) -> DetectorBundle:
    payload = torch.load(path, map_location="cpu")
    return DetectorBundle(**payload)


def bundle_to_arrays(bundle: DetectorBundle) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pca_mean = np.asarray(bundle.pca_mean, dtype=np.float64)
    pca_components = np.asarray(bundle.pca_components, dtype=np.float64)
    feature_mean = np.asarray(bundle.feature_mean, dtype=np.float64)
    inv_cov = np.asarray(bundle.inv_cov, dtype=np.float64)
    return pca_mean, pca_components, feature_mean, inv_cov


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    data_root = Path(args.data_root)
    normal_dir = data_root / "Train" / "No_error"
    if not normal_dir.exists():
        raise FileNotFoundError(f"Training folder not found: {normal_dir}")

    image_paths = iter_images(normal_dir)
    if not image_paths:
        raise RuntimeError(f"No normal images found in {normal_dir}")

    print(f"Loading backbone: {args.backbone}")
    model = load_dinov2(args.backbone, device)
    transform = build_transform(args.image_size)

    print(f"Extracting features from {len(image_paths)} normal training images...")
    feats, _ = extract_features(model, image_paths, transform, device, batch_size=args.batch_size)
    if feats.size == 0:
        raise RuntimeError("Feature extraction produced no vectors.")

    pca_mean, pca_components = fit_pca(feats, variance_keep=args.pca_variance)
    feats_pca = apply_pca(feats, pca_mean, pca_components)
    feature_mean, inv_cov = fit_mahalanobis(feats_pca, regularization=args.regularization)
    train_scores = mahalanobis_scores(feats_pca, feature_mean, inv_cov)
    threshold = pick_threshold(train_scores, percentile=args.threshold_percentile)

    bundle = DetectorBundle(
        backbone=args.backbone,
        pca_mean=pca_mean.astype(np.float64).tolist(),
        pca_components=pca_components.astype(np.float64).tolist(),
        feature_mean=feature_mean.astype(np.float64).tolist(),
        inv_cov=inv_cov.astype(np.float64).tolist(),
        threshold=threshold,
        train_score_mean=float(train_scores.mean()),
        train_score_std=float(train_scores.std(ddof=0)),
    )

    save_bundle(Path(args.output), bundle)
    print(f"Saved detector to {args.output}")
    print(f"Train score mean: {bundle.train_score_mean:.6f}")
    print(f"Train score std:  {bundle.train_score_std:.6f}")
    print(f"Threshold @ p{args.threshold_percentile:.1f}: {bundle.threshold:.6f}")


def predict_scores(
    model: torch.nn.Module,
    bundle: DetectorBundle,
    image_paths: list[Path],
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int,
) -> tuple[list[dict], np.ndarray]:
    pca_mean, pca_components, feature_mean, inv_cov = bundle_to_arrays(bundle)
    feats, ordered_paths = extract_features(model, image_paths, transform, device, batch_size=batch_size)
    feats_pca = apply_pca(feats, pca_mean, pca_components)
    scores = mahalanobis_scores(feats_pca, feature_mean, inv_cov)

    rows: list[dict] = []
    for path, score in zip(ordered_paths, scores):
        rows.append(
            {
                "path": str(path),
                "filename": path.name,
                "score": float(score),
                "prediction": "anomaly" if score > bundle.threshold else "normal",
            }
        )
    return rows, scores


def find_best_threshold(y_true: list[int], scores: np.ndarray) -> tuple[float, dict[str, float]]:
    unique_scores = np.unique(scores)
    if unique_scores.size == 0:
        raise RuntimeError("Cannot tune threshold with no scores.")

    candidates = np.concatenate(
        [
            [unique_scores.min() - 1e-9],
            unique_scores,
            [unique_scores.max() + 1e-9],
        ]
    )

    best_threshold = float(candidates[0])
    best_metrics = {"precision": 0.0, "recall": 0.0, "f1": -1.0, "accuracy": 0.0}

    for threshold in candidates:
        y_pred = (scores > threshold).astype(int)
        tp = int(np.sum((np.asarray(y_true) == 1) & (y_pred == 1)))
        tn = int(np.sum((np.asarray(y_true) == 0) & (y_pred == 0)))
        fp = int(np.sum((np.asarray(y_true) == 0) & (y_pred == 1)))
        fn = int(np.sum((np.asarray(y_true) == 1) & (y_pred == 0)))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        accuracy = (tp + tn) / len(y_true)

        if f1 > best_metrics["f1"] or (
            f1 == best_metrics["f1"] and accuracy > best_metrics["accuracy"]
        ):
            best_threshold = float(threshold)
            best_metrics = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "accuracy": float(accuracy),
            }

    return best_threshold, best_metrics


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    data_root = Path(args.data_root)
    val_root = data_root / "Val"
    if not val_root.exists():
        raise FileNotFoundError(f"Validation folder not found: {val_root}")

    bundle = load_bundle(Path(args.model))
    model = load_dinov2(bundle.backbone, device)
    transform = build_transform(args.image_size)

    all_rows: list[dict] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    scores_all: list[float] = []

    for class_name in ["No_error", "Error"]:
        class_dir = val_root / class_name
        if not class_dir.exists():
            continue
        image_paths = iter_images(class_dir)
        rows, scores = predict_scores(model, bundle, image_paths, transform, device, args.batch_size)
        label = 0 if class_name == "No_error" else 1
        for row, score in zip(rows, scores):
            pred = 1 if row["prediction"] == "anomaly" else 0
            y_true.append(label)
            y_pred.append(pred)
            scores_all.append(float(score))
            row["true_label"] = class_name
            row["correct"] = pred == label
            all_rows.append(row)

    if not y_true:
        raise RuntimeError("No validation images were found.")

    tuned_threshold = bundle.threshold
    tuned_metrics = None
    if args.tune_threshold:
        tuned_threshold, tuned_metrics = find_best_threshold(y_true, np.asarray(scores_all))
        for row in all_rows:
            row["prediction"] = "anomaly" if row["score"] > tuned_threshold else "normal"
            row["correct"] = (row["prediction"] == "anomaly") == (row["true_label"] == "Error")
        y_pred = [1 if row["prediction"] == "anomaly" else 0 for row in all_rows]

    total = len(y_true)
    correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    accuracy = correct / total
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    print("\nSUMMARY")
    print("=" * 72)
    print(f"Model: {bundle.backbone}")
    print(f"Images: {total}")
    print(f"Threshold: {tuned_threshold:.6f}" + (" (tuned on Val)" if args.tune_threshold else ""))
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 score:  {f1:.4f}")
    print(f"Confusion matrix [tn fp; fn tp]: [[{tn}, {fp}], [{fn}, {tp}]]")

    if tuned_metrics is not None:
        print(
            "Best Val metrics during tuning: "
            f"accuracy={tuned_metrics['accuracy']:.4f}, "
            f"precision={tuned_metrics['precision']:.4f}, "
            f"recall={tuned_metrics['recall']:.4f}, "
            f"f1={tuned_metrics['f1']:.4f}"
        )

    print("\nPREDICTIONS")
    for row in all_rows:
        print(
            f"{row['true_label']:8s} -> {row['prediction']:8s} "
            f"score={row['score']:.4f} file={row['filename']}"
        )

    report_path = Path(args.report) if args.report else Path("artifacts/dino_eval_report.csv")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if report_path.suffix.lower() == ".csv":
        with report_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "path",
                    "filename",
                    "true_label",
                    "prediction",
                    "score",
                    "correct",
                ],
            )
            writer.writeheader()
            writer.writerows(all_rows)
    else:
        report_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\nSaved detailed report to {report_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DINOv2 Mahalanobis anomaly detector for AITEX.")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Fit a detector using normal fabric images only.")
    train_p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    train_p.add_argument("--backbone", default=DEFAULT_MODEL_NAME)
    train_p.add_argument("--output", default=str(DEFAULT_ARTIFACT_PATH))
    train_p.add_argument("--device", default="cuda")
    train_p.add_argument("--image-size", type=int, default=224)
    train_p.add_argument("--batch-size", type=int, default=8)
    train_p.add_argument("--pca-variance", type=float, default=0.95)
    train_p.add_argument("--regularization", type=float, default=1e-5)
    train_p.add_argument("--threshold-percentile", type=float, default=99.0)
    train_p.set_defaults(func=train)

    eval_p = sub.add_parser("eval", help="Evaluate the saved detector on Split_Aitex/Val.")
    eval_p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    eval_p.add_argument("--model", default=str(DEFAULT_ARTIFACT_PATH))
    eval_p.add_argument("--device", default="cuda")
    eval_p.add_argument("--image-size", type=int, default=224)
    eval_p.add_argument("--batch-size", type=int, default=8)
    eval_p.add_argument("--report", default="")
    eval_p.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Search validation scores for the threshold that maximizes F1.",
    )
    eval_p.set_defaults(func=evaluate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
