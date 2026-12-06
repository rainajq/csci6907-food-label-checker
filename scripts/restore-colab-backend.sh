#!/usr/bin/env bash

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

SESSION="labellens"

BACKUP="${1:-}"

EXPECTED_SHA="732aab0cc3132f458065ddc75ef12a5ff3e372c6d061ec886085667ae9cbe4ca"

echo "================================================="
echo "LABELLENS COLAB BACKEND RECOVERY"
echo "================================================="

# Verify the local backup.

if [[ -z "$BACKUP" || ! -f "$BACKUP" ]]; then
    echo "[ERROR] Valid deployment backup required."
    echo "Usage: bash scripts/restore-colab-backend.sh /path/to/backup.zip"
    exit 1
fi

echo "$EXPECTED_SHA  $BACKUP" | sha256sum -c -

echo "[OK] Local backup integrity verified."

# Verify that the named runtime exists.

SESSIONS=$(colab --auth=adc sessions 2>&1)

if ! grep -Fq "[$SESSION]" <<< "$SESSIONS"; then
    echo "[ERROR] Named Colab runtime not found."
    echo "Check active sessions before allocating a runtime."
    exit 1
fi

echo "[OK] Named Colab session available."

# Transfer and restore the backend.

ssh \
    -T \
    -i "$HOME/.ssh/id_ed25519" \
    -o IdentitiesOnly=yes \
    -o StrictHostKeyChecking=accept-new \
    -o UserKnownHostsFile="$HOME/.ssh/known_hosts_labellens" \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o ProxyCommand="$HOME/.local/bin/colab --auth=adc ssh --proxy-mode -s $SESSION" \
    root@labellens \
    '
    set -e

    echo "=== CHECKING DEPLOYMENT DIRECTORY ==="

    if [ -f /content/labellens_deployment/backend/main.py ]; then
        echo "[ERROR] Backend already exists."
        echo "Recovery is intended for a fresh runtime."
        exit 1
    fi

    echo "=== RECEIVING BACKUP ==="

    cat > /tmp/labellens_deployment_backup.zip

    echo "=== VERIFYING CHECKSUM ==="

    echo "732aab0cc3132f458065ddc75ef12a5ff3e372c6d061ec886085667ae9cbe4ca  /tmp/labellens_deployment_backup.zip" | sha256sum -c -

    echo "=== RESTORING BACKEND ==="

    mkdir -p /content/labellens_deployment

    python3 -m zipfile -e \
        /tmp/labellens_deployment_backup.zip \
        /content/labellens_deployment

    cd /content/labellens_deployment

    echo "=== VERIFYING GPU CONFIGURATION ==="

    python3 -c "import torch; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); assert torch.__version__ == \"2.14.1+cu130\"; print(torch.cuda.get_device_name(0))"

    echo "=== INSTALLING TESSERACT OCR ==="

    apt-get update -qq
    apt-get install -y tesseract-ocr tesseract-ocr-eng

    echo "=== INSTALLING DEPENDENCIES ==="

    python3 -m pip install \
        -r backend/requirements.txt \
        -c deployment_constraints.txt \
        httpx

    echo "=== VERIFYING RUNTIME ASSETS ==="

    python3 -c "from backend.config import verify_assets; assert verify_assets(); print(\"[OK] Runtime assets verified.\")"

    echo "=== RUNNING AUTOMATED TESTS ==="

    python3 -m unittest discover -s backend/tests -v

    echo "================================================="
    echo "BACKEND RECOVERY SUCCESSFUL"
    echo "================================================="

    echo "Model loaded: No"
    echo "Ready for backend startup: Yes"

    ' < "$BACKUP"

echo "[OK] Recovery completed."
