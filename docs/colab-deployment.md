# LabelLens — Architecture A, B and C Deployment

## Overview

LabelLens uses a local Next.js frontend connected to a
FastAPI inference backend running on Google Colab.

### Architecture A
End-to-End Vision-Language Model.

### Architecture C
Structured VLM extraction, ingredient knowledge base,
deterministic dietary rules and controlled LLM fallback.

### Architecture B
Tesseract OCR followed by text-only LLM inference,
with word-level bounding boxes and confidence scores.

All three architectures share Qwen3-VL-4B-Instruct.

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

    bash scripts/restore-colab-backend.sh /path/to/labellens_deployment_abc_final.zip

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
- approach: A, B or C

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

## Integrated Architecture B

Architecture B and three-way comparison are integrated.

- Tesseract performs OCR.
- Qwen processes the extracted text.
- Word-level coordinates and confidence scores are displayed.
- The response parser handles supported evidence-string
  formatting errors without changing the A and C parsers.
- Missing ingredient evidence can result in Uncertain.
- Technical failures remain distinct from dietary uncertainty.

Comparison mode submits individual requests for A, B and C.
Backend inference is serialized through a shared lock.

## Validation Completed

- Ten automated backend tests passed.
- Architecture A live API inference passed.
- Architecture C live API inference passed.
- Windows-to-Colab SSH port forwarding verified.
- Architecture A live browser inference passed.
- Architecture C live browser inference passed.
- Conditional LLM fallback exercised successfully.
- Suitable and Uncertain decisions demonstrated.
- TypeScript and ESLint validation passed.

Recovery and startup were successfully execution-tested.
The final corrected archive has passed integrity validation,
but recovery from this exact archive remains untested.

## Limitations

LabelLens is a research prototype, not a certified
dietary or allergen safety assessment system.

Model decisions depend on the quality and completeness
of the visible food label.

Colab sessions are temporary and consume compute units.

Runtime assets are distributed separately pending
verification of third-party licensing and provenance.

## Final Integrated Deployment

Archive: labellens_deployment_abc_final.zip

Shared Drive directory: Food_Label_Checker/Deployment/

SHA256:
732aab0cc3132f458065ddc75ef12a5ff3e372c6d061ec886085667ae9cbe4ca

Additional dependencies:
- Tesseract OCR
- English Tesseract language data
- PyTesseract

Transformers remains pinned to 5.24.0.

## Final Integration Validation

- All ten automated backend tests passed.
- Live inference through A, B and C succeeded.
- Three-way comparison succeeded.
- Architecture B evidence-formatting failure resolved.
- Architecture A and C regression tests passed.

These are functional validation results, not benchmark
accuracy measurements.

## SSH Host-Key Changes

A replacement Colab runtime may have a different SSH host key.
Verify the new fingerprint through the authenticated Colab
kernel before replacing the previous known-host entry.
Do not disable SSH host-key verification.
