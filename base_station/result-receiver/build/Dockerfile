FROM debian:bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-zmq \
    python3-websockets \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY main.py record_buffer.py ./

RUN install -d -o 1000 -g 1000 /records
USER 1000:1000

CMD ["python3", "main.py"]
