#!/usr/bin/env bash

set -euo pipefail

SESSION="labellens"
LOCAL_PORT=18000
REMOTE_PORT=8001

export PATH="$HOME/.local/bin:$PATH"

echo "=========================================="
echo "LabelLens Colab Backend"
echo "=========================================="

echo "Checking existing Colab session..."

SESSIONS=$(colab --auth=adc sessions 2>&1)

if ! grep -Fq "[${SESSION}]" <<< "$SESSIONS"; then
    echo "[ERROR] Named Colab session not found."
    echo "Restore the Colab runtime before continuing."
    exit 1
fi

echo "[OK] Colab session found."

exec ssh \
    -T \
    -i "$HOME/.ssh/id_ed25519" \
    -o IdentitiesOnly=yes \
    -o StrictHostKeyChecking=accept-new \
    -o UserKnownHostsFile="$HOME/.ssh/known_hosts_labellens" \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o ProxyCommand="$HOME/.local/bin/colab --auth=adc ssh --proxy-mode -s $SESSION" \
    -L "127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
    root@labellens \
    '
    set -e

    cd /content/labellens_deployment

    python3 -u - << "PYTHON"

import socket
import time
import torch
import uvicorn

from backend.config import verify_assets
from backend.model_loader import load_model
from backend.main import app

HOST = "127.0.0.1"
PORT = 8001

assert verify_assets()
assert torch.cuda.is_available()
assert torch.cuda.is_bf16_supported()
assert torch.__version__ == "2.14.1+cu130"

with socket.socket() as sock:
    sock.bind((HOST, PORT))

print("[OK] Runtime assets verified.")
print("[OK] GPU configuration verified.")
print("[OK] Backend port available.")

start = time.perf_counter()

torch, model, processor, process_vision_info = load_model()

assert next(model.parameters()).dtype == torch.bfloat16
assert not model.training

print("[OK] Shared Qwen model loaded.")
print("GPU:", torch.cuda.get_device_name(0))
print("Loading time:", round(time.perf_counter() - start, 2))
print("[OK] Architecture A available.")
print("[OK] Architecture B available.")
print("[OK] Architecture C available.")

uvicorn.run(
    app,
    host=HOST,
    port=PORT,
    workers=1,
    log_level="info"
)

PYTHON
'
