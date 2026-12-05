# LabelLens — A/C research backend

This is a standalone backend for the existing Next.js UI. It does not replace `app/page.tsx`.
The source functions were taken from `backend_source_inventory.json` and initialized with
the original runtime assets. The service adapter assembles single-image results; it is not
a rerun of the benchmark evaluation.

## Local setup (Python 3.11+)
1. Extract the supplied backend code archive into the repository root.
2. Extract the original `backend_runtime_assets.zip` into `backend/assets` (not the repository root).
3. Install a suitable CUDA-enabled PyTorch build. The original configuration recorded
   torch 2.14.1+cu130 and transformers 5.24.0, an NVIDIA L4, BF16, and model revision
   `ebb281ec70b05090aa6165b016eac8ec08e71b17`. Other builds have not been verified.
4. Install `python -m pip install -r backend/requirements.txt`.
5. Run `python -m pip install httpx` for tests and
   `python -m unittest discover -s backend/tests -v` from the repository root.
6. Run `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` (one worker).
   Model loading is lazy, on first inference. Health verifies the asset startup, not GPU readiness.

`POST /analyze` accepts multipart fields `image` (JPEG/PNG, <=10 MiB), `requirement`
(vegan, vegetarian, gluten_free; gluten is accepted as a UI alias), `approach` (A or C).
The response contains architecture, dietary_requirement, decision, explanation, evidence,
inference_status, inference_time_seconds, model_id, model_revision, details.
A failed A call returns null decision; failed extraction in C produces operational Uncertain.
Fallback failure/truncation retains uncertainty and marks the inference status failed.
Technical failures must be shown separately from dietary suitability.

## Notes
- Model weights are not included; CUDA/BF16 and enough VRAM are required.
- The rule snapshot is retained only as a provenance asset; it is not executed.
- The included tests use synthetic labels and mocked model calls. No real GPU inference is tested.
- No benchmark images, predictions, or ground truth are queried at inference time.
- Original benchmark provenance signatures are retained, not recomputed as new experiment identities.
- The original knowledge base manifest flags its external taxonomy license and source commit as unverified.
  Assets are ignored by Git pending license/provenance review; distribute them separately only as permitted.
- Research demo only; not medical advice or a product safety guarantee.
- Local API only, not a public deployment. The frontend integration and GPU hosting choice remain separate.
