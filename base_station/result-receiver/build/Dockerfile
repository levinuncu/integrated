FROM debian:bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-zmq \
    python3-websockets \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY main.py record_buffer.py ./

CMD ["python3", "main.py"]
