FROM mcr.microsoft.com/devcontainers/python:3.10

# OpenCL development files and CPU runtimes.
# PoCL provides a portable CPU OpenCL implementation for Intel and AMD x86 CPUs.
RUN apt-get update && export DEBIAN_FRONTEND=noninteractive \
    && apt-get install -y --no-install-recommends \
        ocl-icd-opencl-dev \
        clinfo \
        pocl-opencl-icd \
    && apt-get clean -y && rm -rf /var/lib/apt/lists/*

ENV POCL_DEVICES=cpu
# CUDA toolkit is installed by the nvidia-cuda devcontainer feature; ensure nvcc is on PATH.
ENV PATH="/usr/local/cuda/bin:/usr/local/cuda/nvvm/bin:${PATH}"