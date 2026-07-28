#!/bin/bash
cd "$(dirname "$0")"

echo ""
echo "========================================"
echo "  储能设备边缘智能体"
echo "  意图识别 + 语音 + 数据查询 + 知识问答"
echo "========================================"
echo ""

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python3 not found."
    exit 1
fi

# 创建虚拟环境
if [ ! -d ".venv" ]; then
    echo "[1/3] Creating virtual environment..."
    python3 -m venv .venv
    source .venv/bin/activate
    echo "[2/3] Installing dependencies..."
    pip install -r requirements.txt
else
    source .venv/bin/activate
fi

echo "[3/3] Starting server..."
echo ""
echo "  API:     http://localhost:8000"
echo "  Docs:    http://localhost:8000/docs"
echo "  Health:  http://localhost:8000/health"
echo ""

python -m app.main
