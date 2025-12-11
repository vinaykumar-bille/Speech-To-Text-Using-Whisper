from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
import whisper
import wave
import tempfile
import os
import datetime
import asyncio

app = FastAPI(title="Real-Time Whisper")

# Load Whisper model once
model = whisper.load_model("small")


# ----------------------------------------------------------
# FILE UPLOAD TRANSCRIPTION
# ----------------------------------------------------------
@app.post("/transcribe-file")
async def transcribe_file(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    result = model.transcribe(tmp_path)
    os.remove(tmp_path)

    return {
        "text": result["text"],
        "uploaded_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


# ----------------------------------------------------------
# REAL-TIME STREAMING (300ms chunks)
# ----------------------------------------------------------
@app.websocket("/live")
async def live_transcription(ws: WebSocket):
    await ws.accept()

    buffer = b""
    SAMPLE_RATE = 16000
    SAMPLE_WIDTH = 2
    WINDOW_SECONDS = 8.0   # <-- FIXED

    window_size = int(SAMPLE_RATE * SAMPLE_WIDTH * WINDOW_SECONDS)

    try:
        while True:
            chunk = await ws.receive_bytes()
            buffer += chunk

            if len(buffer) >= window_size:

                # write only last 8 seconds
                audio_chunk = buffer[-window_size:]

                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp_path = tmp.name
                    with wave.open(tmp_path, "wb") as wav_file:
                        wav_file.setnchannels(1)
                        wav_file.setsampwidth(SAMPLE_WIDTH)
                        wav_file.setframerate(SAMPLE_RATE)
                        wav_file.writeframes(audio_chunk)

                result = model.transcribe(tmp_path, language=None)
                text = result["text"].strip()

                os.remove(tmp_path)

                if text:
                    await ws.send_text(text)

                # keep last 1 second only
                overlap = int(1.0 * SAMPLE_RATE * SAMPLE_WIDTH)
                buffer = buffer[-overlap:]

    except WebSocketDisconnect:
        print("Client disconnected.")