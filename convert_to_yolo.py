"""
CreateML JSON → YOLO txt 변환 스크립트
clover-4만 추출 (class_id = 0)
"""
import json
import os
from pathlib import Path
from PIL import Image

def convert_createml_to_yolo(json_path: str, images_dir: str, output_dir: str):
    """
    CreateML JSON을 YOLO txt 포맷으로 변환
    
    CreateML 포맷: 
        x, y = 바운딩박스 중심 (픽셀)
        width, height = 바운딩박스 크기 (픽셀)
    
    YOLO 포맷:
        class_id x_center y_center width height (모두 0-1로 정규화)
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    stats = {
        'total_images': 0,
        'images_with_clover4': 0,
        'total_clover4_annotations': 0,
        'skipped_clover3': 0
    }
    
    for item in data:
        image_name = item['image']
        annotations = item.get('annotations', [])
        
        stats['total_images'] += 1
        
        # 이미지 크기 가져오기
        image_path = os.path.join(images_dir, image_name)
        if not os.path.exists(image_path):
            print(f"Warning: Image not found: {image_path}")
            continue
            
        with Image.open(image_path) as img:
            img_width, img_height = img.size
        
        # clover-4 어노테이션만 필터링
        yolo_lines = []
        for ann in annotations:
            label = ann['label']
            
            if label == 'clover-4':
                coords = ann['coordinates']
                x_center = coords['x']
                y_center = coords['y']
                width = coords['width']
                height = coords['height']
                
                # 정규화 (0-1)
                x_center_norm = x_center / img_width
                y_center_norm = y_center / img_height
                width_norm = width / img_width
                height_norm = height / img_height
                
                # 범위 클리핑 (혹시 모를 오류 방지)
                x_center_norm = max(0, min(1, x_center_norm))
                y_center_norm = max(0, min(1, y_center_norm))
                width_norm = max(0, min(1, width_norm))
                height_norm = max(0, min(1, height_norm))
                
                # class_id = 0 (four_leaf_clover)
                yolo_lines.append(f"0 {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}")
                stats['total_clover4_annotations'] += 1
            else:
                stats['skipped_clover3'] += 1
        
        # txt 파일 저장 (어노테이션이 있든 없든 파일 생성)
        txt_name = os.path.splitext(image_name)[0] + '.txt'
        txt_path = os.path.join(output_dir, txt_name)
        
        with open(txt_path, 'w') as f:
            f.write('\n'.join(yolo_lines))
        
        if yolo_lines:
            stats['images_with_clover4'] += 1
    
    return stats


def main():
    base_dir = Path(__file__).parent
    
    splits = ['train', 'valid', 'test']
    
    print("=" * 50)
    print("CreateML → YOLO 변환 시작")
    print("=" * 50)
    
    for split in splits:
        json_path = base_dir / 'data' / split / '_annotations.createml.json'
        images_dir = base_dir / 'data' / split
        output_dir = base_dir / 'data' / split / 'labels'
        
        if not json_path.exists():
            print(f"\n[{split}] JSON 파일 없음, 스킵")
            continue
        
        print(f"\n[{split}] 변환 중...")
        stats = convert_createml_to_yolo(str(json_path), str(images_dir), str(output_dir))
        
        print(f"  - 전체 이미지: {stats['total_images']}")
        print(f"  - clover-4 포함 이미지: {stats['images_with_clover4']}")
        print(f"  - clover-4 어노테이션: {stats['total_clover4_annotations']}")
        print(f"  - 스킵한 clover-3: {stats['skipped_clover3']}")
    
    print("\n" + "=" * 50)
    print("변환 완료!")
    print("=" * 50)


if __name__ == '__main__':
    main()
