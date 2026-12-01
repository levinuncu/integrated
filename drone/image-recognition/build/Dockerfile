FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pi/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY pi/ ./pi/
COPY models/ ./models/

# Fail the build if a required runtime model is missing from the build context.
RUN python3 -c "from pathlib import Path; names = ('yolo26n.onnx', 'fire_smoke.onnx', 'posture.onnx'); missing = [n for n in names if not (Path('/app/models') / n).is_file()]; assert not missing, f'Missing ONNX models: {missing}'" \
    && install -d -o 1000 -g 1000 /app/data/imr_records

USER 1000:1000

CMD ["python3", "pi/main.py", "--output-dir", "/app/data/imr_records"]
