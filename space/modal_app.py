"""Deploy the try-it server on Modal with a T4 GPU, scaled to zero when idle.

  modal deploy space/modal_app.py
"""

import modal

TUNED_REPO = "oluwagbotty/whisper-small-yoruba"


def _fetch_models() -> None:
    import subprocess

    subprocess.run(["ct2-transformers-converter", "--model", TUNED_REPO, "--output_dir", "/models/tuned-ct2",
                    "--quantization", "int8_float16"], check=True)
    from faster_whisper import WhisperModel

    WhisperModel("base", device="cpu", compute_type="int8")  # cache the stock model


image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("bittensor>=11.3,<12", "fastapi", "uvicorn", "python-multipart", "httpx", "numpy", "soundfile",
                 "jiwer>=4", "pydantic>=2", "faster-whisper", "transformers")
    .env({"HF_HOME": "/models/hf", "OHUN_TUNED": "/models/tuned-ct2", "OHUN_DEVICE": "cuda"})
    .run_function(_fetch_models)
    .add_local_python_source("ohun", "space")
)

app = modal.App("ohun-try", image=image)


@app.function(gpu="T4", scaledown_window=240, timeout=600, max_containers=2)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    from space.app import app as fastapi_app

    return fastapi_app
