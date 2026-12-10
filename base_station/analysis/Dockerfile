FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir Pillow==12.0.0

WORKDIR /app
COPY main.py .
CMD ["python", "-u", "main.py"]
