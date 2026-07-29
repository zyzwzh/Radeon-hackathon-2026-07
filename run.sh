#!/usr/bin/env bash
# FrameForge 一键启动脚本 (ComfyUI + FrameForge UI)
# 用法: ./run.sh  (前台运行, Ctrl+C 退出两者)
# 用法: ./run.sh bg  (后台运行, 日志写到 logs/)
set -e

# 使用系统已配好的 ROCm venv (torch 2.9 + cuda True)
PYTHON=${PYTHON:-/opt/venv/bin/python}
COMFYUI_DIR=${COMFYUI_DIR:-/root/ComfyUI}
FF_DIR="$(cd "$(dirname "$0")" && pwd)"

# 检查 ComfyUI
if [ ! -d "$COMFYUI_DIR" ]; then
    echo "[错误] 未找到 ComfyUI 目录: $COMFYUI_DIR"
    echo "请先安装: git clone https://github.com/comfyanonymous/ComfyUI.git $COMFYUI_DIR"
    exit 1
fi

MODE=${1:-fg}
if [ "$MODE" = "bg" ]; then
    mkdir -p "$FF_DIR/logs"
    echo "[后台模式] 日志: $FF_DIR/logs/comfyui.log, logs/frameforge.log"
    $PYTHON "$COMFYUI_DIR/main.py" --listen 0.0.0.0 --port 8188 \
        > "$FF_DIR/logs/comfyui.log" 2>&1 &
    COMFY_PID=$!
    sleep 3
    cd "$FF_DIR" && $PYTHON app.py > "$FF_DIR/logs/frameforge.log" 2>&1 &
    FF_PID=$!
    echo "ComfyUI PID: $COMFY_PID (端口 8188)"
    echo "FrameForge PID: $FF_PID (端口 7860)"
    echo "停止: kill $COMFY_PID $FF_PID"
else
    echo "[前台模式] 启动 ComfyUI (8188) 与 FrameForge (7860)..."
    $PYTHON "$COMFYUI_DIR/main.py" --listen 0.0.0.0 --port 8188 &
    COMFY_PID=$!
    sleep 3
    cd "$FF_DIR" && $PYTHON app.py &
    FF_PID=$!
    trap "kill $COMFY_PID $FF_PID 2>/dev/null; exit" INT TERM
    wait
fi
