"""
YOLOv8 학습 스크립트 - Four-Leaf Clover Detection (Improved)
YOLOv8s-P2 모델 사용 (Small Object Detection 특화)
"""
from ultralytics import YOLO


def train_improved():
    """개선된 설정으로 모델 학습"""
    print("\n" + "=" * 60)
    print("Training YOLOv8s-P2 (Small Object Detection)")
    print("=" * 60 + "\n")

    # P2 모델 (small object 특화) + YOLOv8s 사전학습 가중치
    model = YOLO("yolov8s-p2.yaml").load("yolov8s.pt")

    results = model.train(
        data="dataset.yaml",

        # 학습 설정
        epochs=200,
        patience=50,
        imgsz=640,
        batch=8,
        device="mps",  # Apple Silicon

        # Learning Rate
        lr0=0.01,
        lrf=0.1,
        cos_lr=True,
        warmup_epochs=5.0,

        # Loss weights
        cls=0.75,  # 분류 중요도 증가 (단일 클래스)

        # Augmentation - Geometric
        flipud=0.5,      # 상하 반전 (데이터 2배 효과)
        fliplr=0.5,      # 좌우 반전
        degrees=25.0,    # 회전 ±25°
        scale=0.7,       # 크기 변화 확대
        translate=0.2,   # 이동 변화

        # Augmentation - Color
        hsv_h=0.02,      # Hue 변화
        hsv_s=0.7,       # Saturation 변화
        hsv_v=0.5,       # Value 변화

        # Augmentation - Advanced
        mosaic=1.0,      # Mosaic 활성화
        close_mosaic=15, # 마지막 15 에폭은 mosaic 비활성화
        mixup=0.15,      # MixUp 정규화
        copy_paste=0.1,  # Copy-Paste 증강
        multi_scale=True,  # Multi-scale 학습

        # Optimizer
        optimizer="AdamW",

        # Output
        project="runs",
        name="yolov8s_p2_improved",
        verbose=True,
        plots=True,
        seed=42,
    )

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)
    print(f"\nResults saved in: runs/yolov8s_p2_improved/")
    print(f"Best model: runs/yolov8s_p2_improved/weights/best.pt")

    return results


def main():
    train_improved()


if __name__ == "__main__":
    main()
