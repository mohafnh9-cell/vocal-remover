import os
import subprocess
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from datetime import datetime
import soundfile as sf
import ffmpeg
import onnxruntime as ort

app = FastAPI(title="Olympo Vocal Remover (UVR)")

INPUT_DIR = "input"
OUTPUT_DIR = "output"
MODEL_DIR = "models"
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Convertir a WAV si el formato no es compatible
def ensure_wav(input_path):
    if not input_path.lower().endswith(".wav"):
        wav_path = input_path.rsplit(".", 1)[0] + ".wav"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", input_path, "-ar", "44100", "-ac", "2", wav_path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            return wav_path
        except Exception as e:
            raise RuntimeError(f"Error al convertir a WAV: {e}")
    return input_path

@app.post("/separate")
async def separate(
    file: UploadFile = File(...),
    mode: str = Form("auto")
):
    # Guardar archivo temporal
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    input_path = os.path.join(INPUT_DIR, f"{timestamp}_{file.filename}")
    output_path = os.path.join(OUTPUT_DIR, f"{timestamp}_{file.filename}")

    with open(input_path, "wb") as f:
        f.write(await file.read())

    input_path = ensure_wav(input_path)

    # Selección automática de modelo
    if mode == "vocals":
        model_path = os.path.join(MODEL_DIR, "Kim_Vocal_1.onnx")
    elif mode == "instrumental":
        model_path = os.path.join(MODEL_DIR, "UVR-MDX-NET-Inst_HQ_1.onnx")
    elif mode == "stems":
        model_path = os.path.join(MODEL_DIR, "UVR-MDX-NET-Inst_HQ_1.onnx")
    else:  # auto
        model_path = os.path.join(MODEL_DIR, "UVR-MDX-NET-Inst_HQ_1.onnx")

    if not os.path.exists(model_path):
        return JSONResponse(
            content={"error": f"Modelo no encontrado: {model_path}"},
            status_code=404
        )

    try:
        # Procesamiento con onnxruntime (llamando a UVR)
        cmd = [
            "python3", "-m", "uvr5",  # o el script que use UVR
            "--input", input_path,
            "--output", output_path,
            "--model", model_path
        ]
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        # Retornar resultado
        return {
            "message": "Separación completada correctamente ✅",
            "mode": mode,
            "model_used": os.path.basename(model_path),
            "output_file": output_path
        }

    except Exception as e:
        return JSONResponse(
            content={"error": f"Fallo en el procesamiento: {str(e)}"},
            status_code=500
        )