import io
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from inpainter import TextRemover

remover: TextRemover | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global remover
    remover = TextRemover(gpu=False)
    yield


app = FastAPI(
    title="TexRem — Text Removal API",
    description="Upload an image with text, get back a clean image.",
    lifespan=lifespan,
)


STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.post("/remove-text")
async def remove_text(
    image: UploadFile = File(..., description="Image file (PNG, JPG, WEBP)"),
    confidence: float = Query(
        0.2,
        ge=0.0,
        le=1.0,
        description="Minimum OCR confidence to consider a detection as text",
    ),
    dilate: int = Query(
        3,
        ge=0,
        le=10,
        description="Mask dilation iterations (higher = larger area erased around text)",
    ),
    output_format: str = Query(
        "png",
        description="Output image format: png, jpg, or webp",
    ),
):
    """Remove text from an uploaded image and return the cleaned image."""
    contents = await image.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return Response(content="Invalid image file", status_code=400)

    result, detections = remover.remove_text(
        img, confidence_threshold=confidence, dilate_iterations=dilate
    )

    fmt = output_format.lower()
    ext_map = {"png": ".png", "jpg": ".jpg", "jpeg": ".jpg", "webp": ".webp"}
    media_map = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }

    ext = ext_map.get(fmt, ".png")
    media_type = media_map.get(fmt, "image/png")

    encode_params = []
    if fmt in ("jpg", "jpeg"):
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    elif fmt == "webp":
        encode_params = [cv2.IMWRITE_WEBP_QUALITY, 95]

    _, encoded = cv2.imencode(ext, result, encode_params)

    return Response(
        content=encoded.tobytes(),
        media_type=media_type,
        headers={
            "X-Texts-Found": str(len(detections)),
            "X-Texts-Removed": ", ".join(d["text"] for d in detections),
        },
    )


@app.post("/detect-text")
async def detect_text(
    image: UploadFile = File(...),
    confidence: float = Query(0.2, ge=0.0, le=1.0),
):
    """Detect text in an image without removing it. Useful for previewing."""
    contents = await image.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return Response(content="Invalid image file", status_code=400)

    detections = remover.detect_text(img, confidence_threshold=confidence)

    return {
        "count": len(detections),
        "detections": [
            {
                "text": d["text"],
                "confidence": round(d["confidence"], 3),
                "bbox": d["bbox"].tolist(),
            }
            for d in detections
        ],
    }


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": remover is not None}
