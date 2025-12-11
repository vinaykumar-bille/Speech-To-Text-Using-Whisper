import os
import tempfile
import traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import whisperx
import torch

try:
    from whisperx.diarize import DiarizationPipeline
except Exception:
    DiarizationPipeline = None

# ENV vars
MODEL_NAME = os.getenv("WHISPERX_MODEL", "small")
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")
COMPUTE_TYPE = "int8"   # CPU only

def select_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

DEVICE = select_device()
print(f"[startup] Using device: {DEVICE}")

# Globals
asr_model = None
align_model = None
align_metadata = None
diarization_pipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global asr_model, diarization_pipeline

    print("[startup] Loading WhisperX ASR...")
    asr_model = whisperx.load_model(
        MODEL_NAME,
        DEVICE,
        compute_type=COMPUTE_TYPE if DEVICE == "cpu" else None
    )

    # load diarization optionally
    if HUGGINGFACE_TOKEN and DiarizationPipeline is not None:
        try:
            print("[startup] Loading diarization...")
            diarization_pipeline = DiarizationPipeline(
                use_auth_token=HUGGINGFACE_TOKEN,
                device=DEVICE
            )
        except Exception as e:
            print("[startup] Failed to load diarization:", e)

    print("[startup] Ready.")
    yield
    print("[shutdown] App stopped.")


app = FastAPI(title="Speech-to-text WhisperX", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "device": DEVICE, "model": MODEL_NAME}


@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    global asr_model, align_model, align_metadata, diarization_pipeline

    allowed_ext = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}
    _, ext = os.path.splitext(file.filename or "")
    if ext.lower() not in allowed_ext:
        raise HTTPException(400, f"Allowed: {allowed_ext}")

    tmp_path = None

    try:
        # save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = tmp.name
            tmp.write(await file.read())

        # 1 — ASR
        result = asr_model.transcribe(tmp_path)
        segments = result.get("segments", [])
        language = result.get("language", "en")

        # 2 — Lazy alignment load
        if align_model is None:
            try:
                align_model, align_metadata = whisperx.load_align_model(
                    language_code=language,
                    device=DEVICE
                )
            except Exception:
                align_model = align_metadata = None

        # align words
        aligned = None
        if align_model is not None:
            try:
                aligned = whisperx.align(
                    segments,
                    align_model,
                    align_metadata,
                    tmp_path,
                    DEVICE
                )
            except Exception:
                aligned = None

        # 3 — diarization (optional)
        diarized = None
        if diarization_pipeline:
            try:
                diarized = diarization_pipeline.run(tmp_path)
            except Exception:
                diarized = None

        # 4 — combine results
        if aligned and diarized:
            final = whisperx.combine_results(aligned, diarized)
        elif aligned:
            final = aligned
        else:
            final = {"segments": segments}

        # Build response
        resp = {"language": language, "segments": [], "words": []}

        for seg in final["segments"]:
            resp["segments"].append({
                "start": seg.get("start"),
                "end": seg.get("end"),
                "text": seg.get("text"),
                "speaker": seg.get("speaker")
            })

        if "words" in final:
            for w in final["words"]:
                resp["words"].append({
                    "word": w.get("word"),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "speaker": w.get("speaker")
                })

        return JSONResponse(resp)

    except Exception as e:
        print("ERROR:\n", traceback.format_exc())
        raise HTTPException(500, str(e))

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass