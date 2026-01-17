"""
모델 평가 및 CoreML 변환 스크립트
학습 완료 후 실행
"""
from ultralytics import YOLO
import os
from pathlib import Path


def evaluate_model(model_path: str, name: str):
    """모델 평가"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {name}")
    print(f"Model: {model_path}")
    print(f"{'='*60}\n")
    
    model = YOLO(model_path)
    
    # Validation 데이터셋으로 평가
    results = model.val(data="dataset.yaml", imgsz=640, device="mps")
    
    metrics = {
        'model': name,
        'mAP50': results.box.map50,
        'mAP50-95': results.box.map,
        'precision': results.box.mp,
        'recall': results.box.mr,
    }
    
    print(f"\n--- {name} Results ---")
    print(f"  mAP@0.5:      {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    print(f"  Precision:    {metrics['precision']:.4f}")
    print(f"  Recall:       {metrics['recall']:.4f}")
    
    return metrics


def export_to_coreml(model_path: str, name: str):
    """CoreML로 변환"""
    print(f"\n{'='*60}")
    print(f"Exporting to CoreML: {name}")
    print(f"{'='*60}\n")
    
    model = YOLO(model_path)
    
    # CoreML 변환
    model.export(
        format="coreml",
        imgsz=640,
        nms=True,  # NMS 포함
    )
    
    # 변환된 파일 경로
    export_path = model_path.replace(".pt", ".mlpackage")
    print(f"\nExported to: {export_path}")
    
    return export_path


def main():
    # 결과 저장
    all_results = []
    
    # 모델 경로 찾기
    model_paths = []
    
    # YOLOv8n 모델 찾기
    for n_dir in sorted(Path("runs").glob("yolov8n_clover*")):
        best_pt = n_dir / "weights" / "best.pt"
        if best_pt.exists():
            model_paths.append(("YOLOv8n", str(best_pt)))
    
    # YOLOv8s 모델 찾기
    for s_dir in sorted(Path("runs").glob("yolov8s_clover*")):
        best_pt = s_dir / "weights" / "best.pt"
        if best_pt.exists():
            model_paths.append(("YOLOv8s", str(best_pt)))
    
    if not model_paths:
        print("No trained models found!")
        return
    
    print("\n" + "="*60)
    print("Found models:")
    for name, path in model_paths:
        print(f"  - {name}: {path}")
    print("="*60)
    
    # 1. 모델 평가
    print("\n\n" + "#"*60)
    print("# PHASE 3: MODEL EVALUATION")
    print("#"*60)
    
    for name, path in model_paths:
        metrics = evaluate_model(path, name)
        all_results.append(metrics)
    
    # 결과 비교
    print("\n\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    print(f"{'Model':<12} {'mAP50':<10} {'mAP50-95':<12} {'Precision':<12} {'Recall':<10}")
    print("-"*60)
    for r in all_results:
        print(f"{r['model']:<12} {r['mAP50']:<10.4f} {r['mAP50-95']:<12.4f} {r['precision']:<12.4f} {r['recall']:<10.4f}")
    
    # 최적 모델 선택 (mAP50-95 기준)
    best = max(all_results, key=lambda x: x['mAP50-95'])
    best_idx = all_results.index(best)
    best_name, best_path = model_paths[best_idx]
    
    print(f"\nBest model: {best_name} (mAP50-95: {best['mAP50-95']:.4f})")
    
    # 2. CoreML 변환
    print("\n\n" + "#"*60)
    print("# PHASE 4: COREML EXPORT")
    print("#"*60)
    
    # 모든 모델 변환
    for name, path in model_paths:
        export_to_coreml(path, name)
    
    print("\n\n" + "="*60)
    print("ALL DONE!")
    print("="*60)
    print("\nExported CoreML models:")
    for name, path in model_paths:
        mlpackage = path.replace(".pt", ".mlpackage")
        print(f"  - {name}: {mlpackage}")
    
    print(f"\nRecommended for iOS: {best_name}")
    print("  - Best balance of accuracy and speed")


if __name__ == "__main__":
    main()
