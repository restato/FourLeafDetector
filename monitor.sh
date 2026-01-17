#!/bin/bash
# 학습 진행 상황 모니터링 스크립트

echo "=== YOLOv8 Training Monitor ==="
echo ""

# 프로세스 확인
if pgrep -f "python train.py" >/dev/null; then
	echo "Status: Training in progress"
	echo ""
else
	echo "Status: Training completed or not running"
	echo ""
fi

# 로그 마지막 줄 확인
echo "=== Latest Log ==="
tail -5 training.log 2>/dev/null || echo "No log file"
echo ""

# 결과 확인
echo "=== Training Results ==="
for dir in runs/yolov8n_clover* runs/yolov8s_clover*; do
	if [ -d "$dir" ]; then
		echo ""
		echo "[$dir]"
		if [ -f "$dir/results.csv" ]; then
			lines=$(wc -l <"$dir/results.csv")
			echo "  Epochs completed: $((lines - 1))"
			if [ -f "$dir/weights/best.pt" ]; then
				echo "  Best weights: $dir/weights/best.pt"
			fi
		fi
	fi
done
