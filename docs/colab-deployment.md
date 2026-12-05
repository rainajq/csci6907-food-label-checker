# LabelLens — Architecture A and C Deployment

## Overview

LabelLens uses a local Next.js frontend connected to a
FastAPI inference backend running on Google Colab.

### Architecture A
End-to-End Vision-Language Model.

### Architecture C
Structured VLM extraction, ingredient knowledge base,
deterministic dietary rules and controlled LLM fallback.

Both architectures share Qwen3-VL-4B-Instruct.

## Validated Environment

- Google Colab Pro
- NVIDIA L4 GPU
- BF16 precision
- PyTorch 2.14.1+cu130
- Transformers 5.24.0
- Windows frontend with WSL2 Ubuntu
- Google Colab CLI 0.8.1
- Google Application Default Credentials

## Supported Dietary Requirements

- Vegan
- Vegetarian
- Gluten-free

## Connection Configuration

Frontend: http://localhost:3000

Local forwarded backend: http://127.0.0.1:18000

Remote FastAPI backend: http://127.0.0.1:8001

The backend is accessed through authenticated SSH
port forwarding. No public tunnel is required.

## Start an Existing Deployment

From the project directory in Ubuntu:

    bash scripts/start-colab-backend.sh

Keep the SSH terminal open.

From Windows PowerShell:

    Copy-Item .env.example .env.local
    npm.cmd ci
    npm.cmd run dev

Preserve an existing .env.local if already configured.

Open http://localhost:3000.

## Recover a Deleted Colab Runtime

Confirm that no other Colab runtime is active:

    colab --auth=adc sessions
    colab --auth=adc usage

Allocate a named L4 runtime:

    colab --auth=adc new -s labellens --gpu L4

Restore the verified deployment backup:

    bash scripts/restore-colab-backend.sh /path/to/labellens_deployment_backup.zip

Start the backend:

    bash scripts/start-colab-backend.sh

The deployment backup must be obtained separately from
the project maintainer. It contains the required runtime
assets and dependency constraints.

The recovery script checks the backup checksum and
original PyTorch version.

GPU allocation and runtime availability are not guaranteed.
A replacement runtime may also require SSH host-key
verification.

## API Contract

POST /api/analyze

Multipart form fields:

- image: JPEG or PNG, maximum 10 MiB
- requirement: vegan, vegetarian or gluten_free
- approach: A or C

Response fields:

- architecture
- dietary_requirement
- decision
- explanation
- evidence
- inference_status
- inference_time_seconds
- model_id
- model_revision
- details

Supported decisions:

- Suitable
- Not suitable
- Uncertain

Technical inference failures must be distinguished
from legitimate uncertain dietary decisions.

## Architecture B Integration

Architecture B and three-way comparison are reserved
for subsequent integration.

Relevant frontend files:

- app/page.tsx
- app/lib/analyze.ts
- app/api/analyze/route.ts

Relevant backend files:

- backend/main.py
- backend/service.py
- backend/inference.py
- backend/rules.py
- backend/model_loader.py

Architecture B can extend the existing API contract
while preserving the A and C execution pipelines.

## Validation Completed

- Seven automated backend tests passed.
- Architecture A live API inference passed.
- Architecture C live API inference passed.
- Windows-to-Colab SSH port forwarding verified.
- Architecture A live browser inference passed.
- Architecture C live browser inference passed.
- Conditional LLM fallback exercised successfully.
- Suitable and Uncertain decisions demonstrated.
- TypeScript and ESLint validation passed.

The reusable deployment scripts have been syntax checked
but have not yet been independently execution-tested.

## Limitations

LabelLens is a research prototype, not a certified
dietary or allergen safety assessment system.

Model decisions depend on the quality and completeness
of the visible food label.

Colab sessions are temporary and consume compute units.

Runtime assets are distributed separately pending
verification of third-party licensing and provenance.
