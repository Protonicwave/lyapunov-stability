# Image the model's code runs in. The container is started with no network, a read-only
# root filesystem and a writable tmpfs at /work (see src/lyapunov/sandbox.py).
FROM python:3.12.16-slim

RUN pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1

USER 65534:65534
WORKDIR /work
