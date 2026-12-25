# syntax=docker/dockerfile:1.7
# Exact-reproduction image for PHerc1545 submission 2.
#   build (from the repository root):  docker build -f docker/Dockerfile -t pherc1545 .
#   run:  docker run --gpus all -v $PWD/work:/work -v $PWD/cache:/cache pherc1545
#         (renders the submitted mesh from the public S3 scan into /cache, runs reader-v3 + Studio, builds the images in /work/images
#          and compares them with /repro/submission; add  --render /work/render36.zarr  to reuse an existing render)
# Pinned: villa @ d63d3e96 (vc_render_tifxyz built with its own CI preset, vesuvius env from its committed uv.lock),
#         reader-v3 and Studio weights downloaded at build time from pinned URLs with SHA-256 checks (models.json).
ARG VILLA_COMMIT=d63d3e9687f0c8c864b909c991ca6612d578596c

FROM ubuntu:26.04 AS villa-src
ARG VILLA_COMMIT
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git clone --filter=blob:none https://github.com/ScrollPrize/villa.git /villa && git -C /villa checkout "$VILLA_COMMIT" \
 && test "$(git -C /villa rev-parse HEAD)" = "$VILLA_COMMIT"

# volume-cartographer, built exactly as villa's own volume-cartographer/Dockerfile does (same deps script, same cmake preset)
FROM ubuntu:26.04 AS vc
ARG DEBIAN_FRONTEND=noninteractive
ARG JOBS=4
COPY --from=villa-src /villa/volume-cartographer/scripts/install_build_deps.sh /tmp/install_build_deps.sh
RUN bash /tmp/install_build_deps.sh && rm -f /tmp/install_build_deps.sh
COPY --from=villa-src /villa/volume-cartographer /src
WORKDIR /src
RUN cmake --preset ci-release-gcc && cmake --build --preset ci-release-gcc -j"$JOBS" \
 && cmake --install build/ci-release-gcc --prefix /usr/local --component vc_runtime
# the vc_runtime install component at this commit leaves out libvolcomp.so, which vc_render_tifxyz links against
RUN cp -a build/ci-release-gcc/libs/volcomp/libvolcomp.so* /usr/local/lib/ && ldconfig \
 && vc_render_tifxyz --help > /dev/null

# python: vesuvius (ink inference) from the committed uv.lock, Python 3.14
FROM vc AS final
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /uvx /usr/local/bin/
COPY --from=villa-src /villa /villa
WORKDIR /villa/vesuvius
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_LINK_MODE=copy
RUN uv python install 3.14.8 && uv sync --frozen --python 3.14.8 --extra models --no-install-package volume-cartographer
COPY reproduce /repro/reproduce
COPY submission /repro/submission
ADD --checksum=sha256:ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a \
    https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth \
    /repro/reproduce/models/reader-v3.pth
ADD --checksum=sha256:96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90 \
    https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors \
    /repro/reproduce/models/studio-softloss-20261023-ema.safetensors
WORKDIR /repro
ENTRYPOINT ["/villa/vesuvius/.venv/bin/python", "/repro/reproduce/reproduce.py", "--villa", "/villa/vesuvius", "--python", "/villa/vesuvius/.venv/bin/python", "--volume", "/cache/PHerc1545.zarr"]
CMD ["--out", "/work", "--verify"]
