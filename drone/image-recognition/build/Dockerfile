FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pi/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY pi/ ./pi/
COPY models/*.onnx ./models/

CMD ["python3", "pi/main.py", "--output-dir", "/app/data/imr_records"]
