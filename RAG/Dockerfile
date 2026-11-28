FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

COPY requirements.txt constraints.txt ./

# CPU build of PyTorch, to avoid pulling in GPU libraries
RUN pip install torch==2.14.1 -c constraints.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

RUN pip install -r requirements.txt -c constraints.txt && pip check

# Run as a non-root user that can write to the model/data cache
RUN useradd --create-home --uid 10001 app \
    && mkdir -p "$HF_HOME" \
    && chown -R app:app /home/app

COPY main.py streamlit_app.py ./
COPY rag/ ./rag/

USER app

EXPOSE 8000 8501

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
