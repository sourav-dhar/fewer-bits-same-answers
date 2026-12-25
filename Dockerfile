# A CUDA-capable image with the full gate stack, for running on a GPU host.
#
# The base image and Python version match the Hugging Face Job used for the rehearsal in
# results/rehearsal/. This image itself has not been built by the project yet. PyTorch wheels carry their own CUDA libraries, so the host needs only
# an NVIDIA driver and the NVIDIA Container Toolkit.
#
# No secret is baked in. HF_TOKEN and the GPU rate are passed at run time.

FROM ghcr.io/astral-sh/uv:python3.12-bookworm

ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install the pinned stack first so the layer caches across code edits.
COPY requirements.txt ./
RUN uv pip install --system -r requirements.txt

COPY . .
RUN uv pip install --system --no-deps -e .

# Default: prove the wiring. Override the command to run the full gate, for example:
#   docker run --gpus all --env-file .env qgate \
#     qgate-gate --model qwen2.5-7b-instruct --recipes fp8_w8a8,int4_awq_w4a16 \
#       --suite eval_suite_open.yaml
CMD ["python", "scripts/smoke_test.py"]
