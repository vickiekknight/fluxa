# ============================================================
# Fluxa: Automated Sim-to-Real Robotics Pipeline
# ============================================================
#
# Prerequisites:
#   1. NVIDIA GPU with driver >= 535.129.03
#   2. NGC API key: https://ngc.nvidia.com/setup/api-key
#   3. Login to NGC registry:
#        docker login nvcr.io -u '$oauthtoken' -p <YOUR_NGC_API_KEY>
#
# Build:
#   docker compose build
#
# Run:
#   docker compose up -d
#
# Check latest Isaac Sim tags:
#   https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim
# ============================================================

# 5.1, not 5.0: Isaac Lab v2.3.2 (below) calls wp.transform_compose in its
# Fabric code path, which 5.0's bundled Warp (1.7.1) lacks -- moving a camera
# with Fabric on failed with WarpCodegenError. Isaac Lab's install docs
# recommend 5.1.0 for v2.3.
FROM nvcr.io/nvidia/isaac-sim:5.1.0

# ── Environment ───────────────────────────────────────────────
# OMNI_SERVER is the asset-server folder for this Isaac Sim version; fluxa's
# scripts read their asset root from it, so keep it in step with FROM.
ENV ACCEPT_EULA=Y \
    PRIVACY_CONSENT=Y \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
    DEBIAN_FRONTEND=noninteractive \
    TERM=xterm

USER root

# ── System dependencies ───────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    net-tools \
    lsof \
    pciutils \
    unzip \
    && apt-get autoremove -y \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ── IsaacLab v2.3.2 ──────────────────────────────────────────
# Installs: isaaclab, isaaclab_assets, isaaclab_tasks,
#           isaaclab_rl, isaaclab_mimic, isaaclab_contrib
RUN git clone https://github.com/isaac-sim/IsaacLab.git /isaac-sim/IsaacLab \
    && cd /isaac-sim/IsaacLab \
    && git checkout e10c302cd24 \
    && ln -sf /isaac-sim /isaac-sim/IsaacLab/_isaac_sim \
    && /isaac-sim/IsaacLab/isaaclab.sh --install

# ── CUDA toolkit (nvcc, to compile cuRobo kernels) ───────────
RUN apt-get update && apt-get install -y --no-install-recommends wget \
    && wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends cuda-toolkit-12-8 \
    && rm cuda-keyring_1.1-1_all.deb \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda-12.8 \
    PATH=/usr/local/cuda-12.8/bin:${PATH} \
    TORCH_CUDA_ARCH_LIST="8.9+PTX"

# ── CuRobo ───────────────────────────────────────────────────
# GPU-accelerated motion generation for robot manipulation
RUN git clone https://github.com/NVlabs/curobo.git /isaac-sim/curobo \
    && cd /isaac-sim/curobo \
    && git checkout v0.7.7 \
    && /isaac-sim/python.sh -m pip install --no-cache-dir tomli \
    && /isaac-sim/python.sh -m pip install --no-cache-dir yourdfpy trimesh numpy-quaternion cuda-python \
    && /isaac-sim/python.sh -m pip install --no-cache-dir --no-deps --no-build-isolation .

# ── Fluxa Python dependencies ─────────────────────────────────
COPY requirements.txt /tmp/fluxa_requirements.txt
RUN /isaac-sim/python.sh -m pip install --no-cache-dir --no-deps \
    -r /tmp/fluxa_requirements.txt

# ── OpenUSD bindings for the asset catalogue ─────────────────
# Isaac Sim's Python has `pxr` only inside a running Kit app. usd-core goes in
# its own folder, not site-packages, where a second pxr could shadow Kit's in
# the sim processes; only asset-library's usd_facts.py puts it on sys.path.
RUN /isaac-sim/python.sh -m pip install --no-cache-dir \
    --target /opt/usd-core usd-core==26.11

# ── Fluxa source ─────────────────────────────────────────────
COPY . /isaac-sim/fluxa

# ── Shell aliases ─────────────────────────────────────────────
RUN echo 'alias runapp=/isaac-sim/runapp.sh' >> ~/.bashrc \
    && echo 'alias runheadless=/isaac-sim/runheadless.sh' >> ~/.bashrc \
    && echo 'alias python=/isaac-sim/python.sh' >> ~/.bashrc

WORKDIR /isaac-sim
EXPOSE 8765/tcp
CMD ["tail", "-f", "/dev/null"]