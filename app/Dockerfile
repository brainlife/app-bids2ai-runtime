# Build from the runtime directory with app/build-image. The operator supplies a
# reviewed CUDA/PyTorch base image by immutable digest; no default tag is trusted.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
USER root
COPY . /opt/bids2ai-runtime
RUN python -m pip install --no-cache-dir /opt/bids2ai-runtime \
    && python -c "import torch; assert torch.__version__.split('+')[0] == '2.10.0'"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 65532:65532
WORKDIR /outputs
ENTRYPOINT ["python"]
