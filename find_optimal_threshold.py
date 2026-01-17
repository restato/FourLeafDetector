"""
Find optimal confidence threshold for YOLO model.
Analyzes precision/recall at different thresholds to find the best F1 score.
"""
from ultralytics import YOLO
import numpy as np


def find_optimal_threshold(model_path: str, data_path: str = "dataset.yaml"):
    """Find optimal confidence threshold by analyzing validation results."""
    print(f"\nLoading model: {model_path}")
    model = YOLO(model_path)

    thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    results_data = []

    print("\nTesting different confidence thresholds...")
    print("-" * 70)
    print(f"{'Threshold':>10} | {'Precision':>10} | {'Recall':>10} | {'F1':>10} | {'mAP@0.5':>10}")
    print("-" * 70)

    for conf in thresholds:
        results = model.val(
            data=data_path,
            conf=conf,
            iou=0.5,
            device="mps",
            verbose=False,
            plots=False,
        )

        precision = results.box.mp  # mean precision
        recall = results.box.mr     # mean recall
        map50 = results.box.map50

        # Calculate F1 score
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0

        results_data.append({
            "conf": conf,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "map50": map50,
        })

        print(f"{conf:>10.2f} | {precision:>10.3f} | {recall:>10.3f} | {f1:>10.3f} | {map50:>10.3f}")

    # Find best threshold by F1
    best_by_f1 = max(results_data, key=lambda x: x["f1"])

    # Find best threshold by recall (if recall is more important)
    best_by_recall = max(results_data, key=lambda x: x["recall"])

    print("-" * 70)
    print(f"\n[Best by F1 Score]")
    print(f"  Threshold: {best_by_f1['conf']:.2f}")
    print(f"  Precision: {best_by_f1['precision']:.3f}")
    print(f"  Recall:    {best_by_f1['recall']:.3f}")
    print(f"  F1:        {best_by_f1['f1']:.3f}")

    print(f"\n[Best by Recall (fewer missed detections)]")
    print(f"  Threshold: {best_by_recall['conf']:.2f}")
    print(f"  Precision: {best_by_recall['precision']:.3f}")
    print(f"  Recall:    {best_by_recall['recall']:.3f}")
    print(f"  F1:        {best_by_recall['f1']:.3f}")

    print(f"\n[Recommendation for iOS App]")
    # For a clover detection app, missing clovers is worse than false positives
    # Users can dismiss false positives, but they can't find missed clovers
    # Recommend a threshold that balances but leans toward recall
    balanced = [r for r in results_data if r["recall"] >= 0.8 and r["precision"] >= 0.7]
    if balanced:
        recommended = max(balanced, key=lambda x: x["f1"])
        print(f"  Recommended threshold: {recommended['conf']:.2f}")
        print(f"  (Recall >= 80%, Precision >= 70%)")
    else:
        print(f"  Recommended threshold: {best_by_f1['conf']:.2f}")
        print(f"  (Best F1 score)")

    return results_data


if __name__ == "__main__":
    model_path = "runs/yolov8s_p2_improved/weights/best.pt"
    find_optimal_threshold(model_path)
