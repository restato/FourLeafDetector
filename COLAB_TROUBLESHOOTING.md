# Colab 에러 해결 가이드

## 문제
```
FileNotFoundError: Dataset 'dataset.yaml' images not found, missing path '/content/data/valid/images'
```

## 원인
데이터셋 경로가 Colab 환경에 맞지 않음

## 해결 방법

### 방법 1: Colab에서 직접 수정 (빠름)

압축 해제 후, dataset.yaml 생성 셀을 다음과 같이 수정:

```python
%%writefile dataset.yaml
# Four-Leaf Clover Detection Dataset
path: /content
train: data/train/images
val: data/valid/images
test: data/test/images

# Classes
names:
  0: four_leaf_clover

# Number of classes
nc: 1
```

### 방법 2: 업데이트된 노트북 사용 (권장)

1. 로컬에서 업데이트된 `colab_training.ipynb` 다시 업로드
2. 모든 셀을 순서대로 실행

## 실행 순서

1. **GPU 확인**
```python
!nvidia-smi
```

2. **Ultralytics 설치**
```python
!pip install -q ultralytics
```

3. **데이터셋 업로드**
```python
from google.colab import files
uploaded = files.upload()  # clover_dataset.zip 선택
```

4. **압축 해제**
```python
!unzip -q clover_dataset.zip
!ls data/train/images | wc -l  # 1062개 확인
!ls data/valid/images | wc -l  # 131개 확인
```

5. **dataset.yaml 생성**
```python
%%writefile dataset.yaml
path: /content
train: data/train/images
val: data/valid/images
test: data/test/images

names:
  0: four_leaf_clover

nc: 1
```

6. **학습 시작**
```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

results = model.train(
    data='dataset.yaml',
    epochs=100,
    imgsz=640,
    patience=20,
    batch=16,
    device=0,
    optimizer='AdamW',
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=15.0,
    translate=0.1,
    scale=0.5,
    verbose=True,
    plots=True,
    name='yolov8n_clover_gpu',
    project='runs',
)
```

## 예상 결과

- **학습 시간**: 약 30-40분 (GPU T4 기준)
- **최종 mAP**: 40-50% (현재 38%보다 향상)
- **모델 크기**: 약 6MB (CoreML)

## 문제 해결

### "No space left on device" 에러
```python
# 불필요한 파일 삭제
!rm -rf /root/.cache
!df -h  # 디스크 공간 확인
```

### "Out of memory" 에러
```python
# 배치 크기 줄이기
results = model.train(
    batch=8,  # 16 → 8로 감소
    ...
)
```

### 학습 중단 시
```python
# 체크포인트에서 재개
model = YOLO('runs/yolov8n_clover_gpu/weights/last.pt')
results = model.train(resume=True)
```
