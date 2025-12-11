import websocket
import pyaudio
import time

WS_URL = "ws://127.0.0.1:8000/live"


def main():
    print("Connecting to server:", WS_URL)
    ws = websocket.WebSocket()
    ws.connect(WS_URL)
    ws.settimeout(0.2)

    p = pyaudio.PyAudio()

    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=16000,
        input=True,
        frames_per_buffer=1024
    )

    print("\n🎤 Speak now... (Ctrl+C to stop)\n")

    try:
        while True:
            # read microphone chunk
            data = stream.read(1024, exception_on_overflow=False)

            # send raw PCM audio to server
            try:
                ws.send(data, opcode=websocket.ABNF.OPCODE_BINARY)
            except Exception:
                pass  # ignore send timeouts

            # receive STT updates
            try:
                msg = ws.recv()
                if msg and msg.strip():
                    print("\n📝 Whisper says:", msg)
            except Exception:
                pass  # ignore recv timeouts

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        ws.close()


if __name__ == "__main__":
    main()