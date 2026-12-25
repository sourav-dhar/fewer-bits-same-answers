# A CUDA image with the full gate stack, for running the harness on a GPU host.
#
# The config, gate, cost, and report layers do not need this image; run those with a plain
# Python and `pip install -e .`. This image is for the GPU work: quantize, evaluate, and
# benchmark. NVFP4 additionally needs a Blackwell GPU and the NVIDIA toolchain (see README).
#
# No secret is baked in. HF_TOKEN and the GPU rate are passed at run time via -e / --env-file.

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.11 python3.11-venv python3-pip git \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python

WORKDIR /app

# Install the pinned stack first so the layer caches across code edits.
COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

# Then the package itself.
COPY . .
RUN python -m pip install -e .

# Default: prove the wiring. Override the command to run the full gate, for example:
#   docker run --gpus all --env-file .env qgate \
#     python scripts/run_gate.py --model llama-4-scout \
#       --recipes fp8_w8a8,int4_awq_w4a16,int4_gptq_w4a16 --limit 500
CMD ["python", "scripts/smoke_test.py"]
