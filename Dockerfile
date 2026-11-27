FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /lab

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY rag ./rag
COPY data/eval ./data/eval

USER 65534:65534
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8080"]
