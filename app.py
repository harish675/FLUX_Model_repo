import torch
import io
import base64
import os
import datetime
from diffusers import FluxPipeline
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
from huggingface_hub import login

load_dotenv()

# ── Logger ────────────────────────────────────────────────
def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")

# ── Load model on startup ─────────────────────────────────
pipe = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipe

    log("🔐 Logging into HuggingFace...")
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN env variable not set!")
    login(token=hf_token)
    log("✅ HuggingFace login successful")

    log("📦 Loading FLUX.1-schnell model...")
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell",
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    log("✅ Model loaded and ready!")

    yield  # server runs here

    log("🛑 Shutting down...")

# ── FastAPI App ───────────────────────────────────────────
app = FastAPI(
    title="FLUX.1 Schnell API",
    description="Text to Image API using FLUX.1-schnell",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Request Schema ────────────────────────────────────────
class GenerateRequest(BaseModel):
    prompt: str
    steps: int = 4
    seed: int = 42
    width: int = 512
    height: int = 512
    return_format: str = "base64"   # "base64" or "image"

# ── Routes ────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "running",
        "model": "FLUX.1-schnell",
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": pipe is not None,
        "timestamp": datetime.datetime.now().isoformat(),
    }

@app.post("/generate")
def generate(req: GenerateRequest):
    global pipe

    # ── Validations ───────────────────────────────────────
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    if not 1 <= req.steps <= 8:
        raise HTTPException(status_code=400, detail="Steps must be between 1 and 8")

    if not 256 <= req.width <= 1024 or not 256 <= req.height <= 1024:
        raise HTTPException(status_code=400, detail="Width and height must be between 256 and 1024")

    if req.return_format not in ["base64", "image"]:
        raise HTTPException(status_code=400, detail="return_format must be 'base64' or 'image'")

    if pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet, try again in a moment")

    # ── Generate ──────────────────────────────────────────
    log(f"🖼️  prompt='{req.prompt}' steps={req.steps} seed={req.seed} size={req.width}x{req.height}")

    torch.cuda.empty_cache()
    start = datetime.datetime.now()

    try:
        image = pipe(
            req.prompt,
            guidance_scale=0.0,
            num_inference_steps=req.steps,
            max_sequence_length=256,
            generator=torch.Generator("cpu").manual_seed(req.seed),
            height=req.height,
            width=req.width,
        ).images[0]
    except Exception as e:
        log(f"❌ Generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    elapsed = (datetime.datetime.now() - start).total_seconds()
    log(f"✅ Done in {elapsed:.1f}s")

    # ── Return as PNG directly ────────────────────────────
    if req.return_format == "image":
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/png", headers={
            "X-Generation-Time": str(elapsed),
            "X-Prompt": req.prompt,
        })

    # ── Return as base64 JSON ─────────────────────────────
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    return JSONResponse({
        "success": True,
        "prompt": req.prompt,
        "image_base64": img_b64,
        "format": "PNG",
        "size": f"{req.width}x{req.height}",
        "steps": req.steps,
        "seed": req.seed,
        "time_seconds": round(elapsed, 2),
    })
