"""
현재 best 모델을 평가하고 CoreML로 변환
"""
from ultralytics import YOLO
import os

def main():
    # 최신 best 모델 로드 (Epoch 49)
    model_path = "runs/yolov8n_clover2/weights/best.pt"
    print(f"\nLoading model: {model_path}")
    
    model = YOLO(model_path)
    
    # 1. 검증 데이터로 평가
    print("\n" + "="*60)
    print("Evaluating model on validation set")
    print("="*60)
    
    results = model.val(
        data="dataset.yaml",
        device="mps"
    )
    
    print("\n" + "="*60)
    print("Validation Results:")
    print("="*60)
    print(f"mAP@0.5: {results.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {results.box.map:.4f}")
    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall: {results.box.mr:.4f}")
    
    # 2. CoreML로 변환
    print("\n" + "="*60)
    print("Exporting to CoreML")
    print("="*60)
    
    export_path = model.export(
        format="coreml",
        imgsz=640,
        nms=True,  # NMS 포함
    )
    
    print(f"\nCoreML model exported to: {export_path}")
    
    # 파일 크기 확인
    if os.path.exists(export_path):
        size_mb = os.path.getsize(export_path) / (1024 * 1024)
        print(f"Model size: {size_mb:.2f} MB")
    
    # 3. 테스트 이미지로 추론 테스트 (있으면)
    test_images = "data/valid"  # 검증 이미지로 테스트
    if os.path.exists(test_images):
        print("\n" + "="*60)
        print("Running inference on sample images")
        print("="*60)
        
        predict_results = model.predict(
            source=test_images,
            save=True,
            project="runs/test_predictions",
            name="epoch49_test",
            conf=0.25,  # Confidence threshold
            device="mps",
            max_det=10,  # Maximum detections per image
        )
        
        print(f"\nPredictions saved to: runs/test_predictions/epoch49_test/")
        print(f"Total images processed: {len(predict_results)}")
    
    print("\n" + "="*60)
    print("Export completed!")
    print("="*60)
    print(f"\niOS에서 사용할 모델: {export_path}")
    print("\n다음 단계:")
    print("1. Xcode 프로젝트에 .mlpackage 파일 추가")
    print("2. Vision framework로 모델 로드")
    print("3. 실시간 카메라 피드에서 네잎클로버 검출")

if __name__ == "__main__":
    main()
