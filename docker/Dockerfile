# YOLO vs D3 vs d1 benchmark images for Jetson Orin (JetPack 7, CUDA 13 SBSA). The GPU driver comes in through CDI
# (docker run --device nvidia.com/gpu=all); CUDA, cuDNN, TensorRT and PyTorch come from pip wheels inside the image.
#   base: Python, NumPy, OpenCV (camera studio, dataset preparation)
#   full: + PyTorch, Transformers, TensorRT, Ultralytics (model export, YOLO and D3 runners)
#   d1:   full with transformers 5.19, which Liquid AI's d1 code needs (D3's code is pinned to 5.17.0)
FROM ubuntu:24.04 AS base
LABEL vision-bench=1
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH
# gcc and python3-dev: Triton compiles a small launcher module the first time it runs.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv python3-dev gcc libc6-dev ca-certificates curl unzip \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/venv
RUN pip install numpy==2.5.4 opencv-python-headless==5.1.0.95 pillow==13.0.0

FROM base AS full
RUN pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 torchvision==0.29.1
RUN pip install transformers==5.17.0 accelerate==1.16.0 safetensors==0.8.0 huggingface_hub==1.33.0 \
    einops==0.8.2 tokenizers==0.23.3
RUN pip install --extra-index-url https://pypi.nvidia.com tensorrt-cu13==11.5.0.63
# Ultralytics only exports the YOLO models to ONNX; it pulls the GUI build of OpenCV, swapped back for headless.
RUN pip install ultralytics==8.4.230 onnx==1.23.2 onnxslim onnxconverter-common \
 && pip uninstall -y opencv-python \
 && pip install --force-reinstall --no-deps opencv-python-headless==5.1.0.95
# D3's fast Gated DeltaNet kernels live outside the venv: a run switches them on by adding /opt/fla to PYTHONPATH,
# so the same image measures D3 with and without them.
RUN pip install --no-deps --target /opt/fla flash-linear-attention==0.5.2 fla-core==0.5.2
WORKDIR /work

# Only transformers changes: 5.19.0 takes the huggingface_hub, tokenizers and safetensors versions already installed.
FROM full AS d1
ENV BENCH_IMAGE=d1
RUN pip install --no-deps transformers==5.19.0 && python -c "import transformers, tokenizers, huggingface_hub; print(transformers.__version__)"
