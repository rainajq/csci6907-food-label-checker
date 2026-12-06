"""Local research API; run from repository root with uvicorn backend.main:app."""
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from .config import verify_assets
from .service import analyze

logger = logging.getLogger(__name__)
MAX_BYTES = 10 * 1024 * 1024

@asynccontextmanager
async def lifespan(app):
    verify_assets()
    yield

app = FastAPI(title="LabelLens Research Backend", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "approaches": ["A", "B", "C"],
            "requirements": ["vegan", "vegetarian", "gluten_free"],
            "model_loading": "on first analysis"}

@app.post("/analyze")
def analyze_label(
    image: UploadFile = File(...),
    requirement: Literal["vegan", "vegetarian", "gluten_free", "gluten"] = Form(...),
    approach: Literal["A", "B", "C"] = Form(...),
):
    if image.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "Upload a JPG or PNG image.")
    payload = image.file.read(MAX_BYTES + 1)
    if not payload:
        raise HTTPException(400, "Image is empty.")
    if len(payload) > MAX_BYTES:
        raise HTTPException(413, "Image must be at most 10 MB.")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "label"
        path.write_bytes(payload)
        try:
            with Image.open(path) as im:
                if im.format not in ("JPEG", "PNG"):
                    raise HTTPException(415, "Invalid image format.")
                im.verify()
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(400, "Image cannot be read.") from None
        try:
            return analyze(path, "gluten_free" if requirement == "gluten" else requirement, approach)
        except Exception:
            logger.exception("Analysis failed")
            raise HTTPException(503, "Analysis unavailable. Check the backend console.") from None
