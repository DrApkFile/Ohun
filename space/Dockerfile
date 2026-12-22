FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt
COPY --chown=user . .
RUN pip install --no-cache-dir --user --no-deps .
# Fetch both models at build time so the first judge doesn't wait. The tuned
# model is converted to CTranslate2 int8: same weights, about 4x faster on CPU.
RUN ct2-transformers-converter --model oluwagbotty/whisper-small-yoruba --output_dir /home/user/models/tuned-ct2 --quantization int8 \
 && python -c "from ohun.miner import load_transcriber as l; l('base'); l('/home/user/models/tuned-ct2')"
ENV OHUN_TUNED=/home/user/models/tuned-ct2
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "space.app:app", "--host", "0.0.0.0", "--port", "7860"]
