"""Deploy the tuned model's try-it server on Modal, on plain processors.

The page gets the stock model from Groq, so this server loads only the
Yoruba-tuned miner. It asks for a quarter of a core while idle and may use up
to four while transcribing, scales to zero after five quiet minutes, runs at
most one container, and stops answering after OHUN_DAILY_CAP clips a day.

  modal deploy space/modal_app.py      # switch on
  modal app stop ohun-try              # switch off
"""

import modal

TUNED_REPO = "oluwagbotty/whisper-small-yoruba"


def _fetch_model() -> None:
    import subprocess

    subprocess.run(["ct2-transformers-converter", "--model", TUNED_REPO, "--output_dir", "/models/tuned-ct2",
                    "--quantization", "int8"], check=True)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("bittensor>=11.3,<12", "fastapi", "uvicorn", "python-multipart", "httpx", "numpy", "soundfile",
                 "jiwer>=4", "pydantic>=2", "faster-whisper", "transformers")
    .env({"HF_HOME": "/models/hf", "OHUN_TUNED": "/models/tuned-ct2", "OHUN_MODELS": "tuned",
          "OHUN_DAILY_CAP": "150", "OHUN_CPU_THREADS": "4", "OHUN_CAP_DICT": "ohun-try-daily"})
    .run_function(_fetch_model)
    .add_local_python_source("ohun", "space")
)

app = modal.App("ohun-try", image=image)


@app.cls(cpu=(0.25, 4.0), memory=(1536, 3072), scaledown_window=300, timeout=600, max_containers=1,
         enable_memory_snapshot=True)
@modal.concurrent(max_inputs=8)
class Try:
    @modal.enter(snap=True)
    def load(self) -> None:
        # Loaded once, then saved in a memory snapshot so later cold starts
        # restore it instead of reading the model from disk again.
        import os

        os.environ["OHUN_WARM_ON_STARTUP"] = "0"
        from space import app as server

        server.load_models()
        self.server = server

    @modal.enter(snap=False)
    def warm(self) -> None:
        self.server.warm_up()

    @modal.asgi_app()
    def web(self):
        return self.server.app
