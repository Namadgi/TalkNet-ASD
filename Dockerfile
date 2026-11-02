# ---------------------------------------------------------------------------
# Stage 1 (BM-514): build FFmpeg with NVDEC/CUVID on the CUDA -devel image.
# The runtime base below has no nvcc, so the hardware-decode FFmpeg is compiled
# here and the binaries are copied into the runtime stage. The resulting FFmpeg
# still does software decode, so it serves both the NVDEC path and the CPU
# fallback. libnvcuvid.so is provided at run time by the NVIDIA driver (needs
# NVIDIA_DRIVER_CAPABILITIES to include "video"; set in the runtime stage).
# ---------------------------------------------------------------------------
FROM nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04 AS ffmpeg-builder

ARG DEBIAN_FRONTEND=noninteractive
# CUVID headers pinned to a tag compatible with older (11.x) drivers. Works on
# both the T4 (sm_75) and the L4 (sm_89) ml-asd-golden GPU: NVDEC is fixed-function
# hardware driven through the CUDA driver API, so no arch-specific kernels are built.
ARG NV_CODEC_HEADERS_TAG=n11.1.5.3
ARG FFMPEG_VERSION=6.0

RUN apt-get update && apt-get install --no-install-recommends -y \
    build-essential ca-certificates git nasm yasm pkg-config \
    && rm -rf /var/lib/apt/lists/*

# nv-codec-headers: the NVIDIA Video Codec SDK stubs FFmpeg configures against.
RUN git clone --depth 1 --branch ${NV_CODEC_HEADERS_TAG} \
      https://github.com/FFmpeg/nv-codec-headers.git /tmp/nv-codec-headers \
    && make -C /tmp/nv-codec-headers install

# Build FFmpeg with the cuvid decoders (h264/hevc/vp9), the generic CUDA hwaccel,
# and libnpp for GPU scaling (scale_npp, Option B). No --enable-cuda-nvcc: NVDEC
# decode and NPP scaling are prebuilt library calls, not custom CUDA kernels, so
# no nvcc and no GPU arch flags (CUDA 11.6 nvcc can't target sm_89 anyway).
# FFmpeg's built-in decoders cover the CPU fallback and the aac/opus audio in our
# corpus. libnvcuvid.so is provided by the driver at run time; libnpp*.so are
# copied into the runtime stage below.
RUN git clone --depth 1 --branch n${FFMPEG_VERSION} \
      https://github.com/FFmpeg/FFmpeg.git /tmp/ffmpeg \
    && cd /tmp/ffmpeg \
    && ./configure \
        --prefix=/opt/ffmpeg \
        --enable-cuvid \
        --enable-nvdec \
        --enable-libnpp \
        --enable-nonfree \
        --extra-cflags=-I/usr/local/cuda/include \
        --extra-ldflags=-L/usr/local/cuda/lib64 \
        --disable-doc --disable-ffplay \
    && make -j"$(nproc)" \
    && make install

# Stage the NPP runtime libs into a plain dir: /usr/local/cuda is a symlink, which
# Docker's COPY --from glob won't follow, but a shell cp resolves it fine.
RUN mkdir -p /opt/npp && cp -P /usr/local/cuda/lib64/libnpp*.so* /opt/npp/

# ---------------------------------------------------------------------------
# Stage 2: runtime (unchanged base; adds the NVDEC FFmpeg from stage 1).
# ---------------------------------------------------------------------------
FROM nvidia/cuda:11.6.2-cudnn8-runtime-ubuntu20.04
# FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu20.04

ENV PYTHONUNBUFFERED TRUE

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
    ca-certificates \
    g++ \
    python3-dev \
    python3-distutils \
    python3-venv \
    openjdk-11-jre-headless \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/* \
    && cd /tmp \
    && curl -O https://bootstrap.pypa.io/pip/3.8/get-pip.py \
    && python3 get-pip.py \
    && rm get-pip.py

RUN python3 -m venv /home/venv

ENV PATH="/home/venv/bin:$PATH"

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3 1
RUN update-alternatives --install /usr/local/bin/pip pip /usr/local/bin/pip3 1

RUN pip install -U pip setuptools

# For CUDA  install 
RUN export USE_CUDA=1
ARG CUDA=1
RUN if [ "$CUDA" = "1" ]; then \
        pip install nvgpu; \
    fi

# Extra libraries for opencv
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install --no-install-recommends -y  \
    bzip2 \
    g++ \
    git \
    git-lfs \
    graphviz \
    libgl1-mesa-glx \
    libhdf5-dev \
    openmpi-bin \
    wget \
    python3-tk && \
    rm -rf /var/lib/apt/lists/*

# Pip dependencies
COPY requirements.txt /home/model-server/requirements.txt
RUN pip install --no-cache-dir -r /home/model-server/requirements.txt

# OpenTelemetry (GCP exporters)
RUN pip install \
    opentelemetry-api \
    opentelemetry-sdk \
    opentelemetry-exporter-gcp-trace \
    opentelemetry-exporter-gcp-monitoring \
    google-cloud-trace \
    google-cloud-monitoring

# Add user for execute the commands 
RUN useradd -m model-server

# Install extra packages
RUN pip install torchserve torch-model-archiver
RUN pip install pyyaml

RUN apt-get -y update
RUN apt-get -y upgrade

# FFmpeg with NVDEC/CUVID from the builder stage (BM-514), replacing apt ffmpeg.
# Still software-capable, so it covers the CPU fallback path too. The driver's
# libnvcuvid.so is mounted by the NVIDIA Container Runtime only when the "video"
# capability is granted — without it NVDEC init fails and decode falls back to CPU.
COPY --from=ffmpeg-builder /opt/ffmpeg/bin/ffmpeg  /usr/local/bin/ffmpeg
COPY --from=ffmpeg-builder /opt/ffmpeg/bin/ffprobe /usr/local/bin/ffprobe
# NPP runtime libs for scale_npp (Option B), staged to /opt/npp in the builder.
# The cuvid decode path (Option A) does not need these; only loaded when
# ASD_NVDEC_SCALE=npp.
COPY --from=ffmpeg-builder /opt/npp/ /usr/local/cuda/lib64/
RUN ldconfig
# `all` includes the `video` capability NVDEC needs and is the value validated
# on Cloud Run L4 (BM-514). The narrower `compute,utility,video` was not
# reliably accepted by the Cloud Run GPU runtime.
ENV NVIDIA_DRIVER_CAPABILITIES=all

RUN pip install gdown

RUN mkdir /home/dependencies && \
    cd /home/dependencies && \
    GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/hhj1897/face_detection.git && \
    cd /home/dependencies/face_detection && \
    gdown https://drive.google.com/uc?id=15zP8BP-5IvWXWZoYTNdvUJUiBqZ1hxu1 && \
    gdown https://drive.google.com/uc?id=14KX6VqF69MdSPk3Tr9PlDYbq7ArpdNUW && \
    gdown https://drive.google.com/uc?id=1KafnHz7ccT-3IyddBsL5yi2xGtxAKypt && \
    mv mobilenet0.25_Final.pth ibug/face_detection/retina_face/weights/ && \
    mv Resnet50_Final.pth      ibug/face_detection/retina_face/weights/ && \
    mv sfd_face.pth            ibug/face_detection/s3fd/weights/s3fd_weights.pth && \
    pip install -e .

RUN pip install setuptools==69.5.1

# Install FastAPI dependencies
RUN pip install fastapi uvicorn python-multipart pydantic

# FastAPI Configuration
# Create app directory
RUN mkdir -p /home/app
WORKDIR /home/app

# Copy application code
COPY src/ /home/app/src/
COPY app.py /home/app/
COPY docker-entrypoint.sh /home/app/docker-entrypoint.sh
RUN chmod +x /home/app/docker-entrypoint.sh

# Configure OpenTelemetry env (sane defaults; override at deploy time)
ENV OTEL_ENV=gcp
ENV OTEL_SERVICE_NAME=mono-service
ENV OTEL_TRACES_EXPORTER=cloud_trace
ENV OTEL_METRICS_EXPORTER=cloud_monitoring

# Create user for running the application
RUN useradd -m appuser && \
    chown -R appuser:appuser /home/app

ENV GOOGLE_CLOUD_PROJECT=biometry-416410

# Switch to non-root user
USER appuser

# Expose port for FastAPI
EXPOSE 8080

# Run the application.
# Single worker: one process owns the one model on the one GPU. In-process
# concurrency comes from the event loop + the stage-bounded thread pools in
# MonoService (ASD_CPU_WORKERS CPU threads, 1 GPU thread). A second worker would
# duplicate the model in VRAM and break GPU serialization.
ENTRYPOINT ["/home/app/docker-entrypoint.sh"]
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
