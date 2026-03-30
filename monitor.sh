#!/bin/bash
# GAN 訓練監控腳本
# 每小時檢查一次，訓練完成後自動 push 到 GitHub

LOG="/home/how/.openclaw/workspace/train.log"
WORKSPACE="/home/how/.openclaw/workspace"

while true; do
    sleep 3600  # 每小時檢查

    # 檢查 train.py 是否還在跑
    if ! pgrep -f "python3.14 train.py" > /dev/null 2>&1; then
        echo "[$(date)] 訓練已結束，準備推送結果..."

        cd "$WORKSPACE"

        # 確認 results 目錄存在
        if [ -d "results" ]; then
            git add -A
            git commit -m "feat: 加入 GAN 訓練結果圖片

- epoch 100 / 20000 / 30000 / 50000 生成結果
- 最終 64 張展示圖
- 損失曲線
- README 自動更新"
            git push origin master
            echo "[$(date)] 已推送到 GitHub ✅"
        else
            echo "[$(date)] 沒有找到 results 目錄"
        fi

        exit 0
    else
        # 顯示進度
        LATEST=$(grep -E '^\[' "$LOG" | tail -1)
        echo "[$(date)] 訓練中: $LATEST"
    fi
done
