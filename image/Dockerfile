# ---------------------------------------------------------------------------
# Two-stage build: AWS Deep Learning Container -> Slinky slurmd.
#
# WHY A CUSTOM IMAGE IS UNAVOIDABLE:
#   Slinky runs slurmd ITSELF as the container. There is no per-job container
#   runtime (no Enroot/Pyxis, no `srun --container-image`). So whatever your
#   job needs at runtime -- torch, CUDA, EFA libs, peft, trl -- must already be
#   inside the slurmd image. Meanwhile the DLC has torch+CUDA+EFA but no
#   slurmd, and the Slinky slurmd image has no torch. Neither side ships both.
#
# Derived from awslabs/ai-on-eks blueprints/training/slinky-slurm, with five
# deliberate changes, each marked CHANGED below.
# ---------------------------------------------------------------------------

ARG DLC_IMAGE=763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.9.0-gpu-py312-cu130-ubuntu22.04-ec2
ARG SLURMD_BASE=ghcr.io/slinkyproject/slurmd:26.05.2-ubuntu24.04

# Stage 1 -- the DLC we harvest CUDA / EFA / OpenMPI / Python from.
FROM ${DLC_IMAGE} AS dlc

# Stage 2 -- the image the operator actually runs as a compute node.
FROM ${SLURMD_BASE}

# Must match the DLC's Python. 2.9.0-py312 -> 3.12.
# CHANGED(1): the blueprint's default DLC is torch 2.6/cu126. We use torch 2.9/
# cu130 (EOP 2026-10-15). We deliberately do NOT use the 2.10/2.11 DLCs: they
# move to py313, which breaks the ~6 COPY layers and the symlink fix below,
# and peft/trl wheels on 3.13 are a gamble for no gain.
ARG PYTHON_SHORT_VERSION=3.12

RUN mkdir -p /var/spool/slurmd

ENV CUDA_HOME="/usr/local/cuda" \
    EFA_PATH="/opt/amazon/efa" \
    OPEN_MPI_PATH="/opt/amazon/openmpi"

# VERIFIED against DLC 2.9.0 by listing the image, not copied from the
# blueprint: the ofi-nccl libs are directly in /opt/amazon/ofi-nccl/lib, NOT in
# an x86_64-linux-gnu/ subdirectory (the blueprint's path is stale and silently
# contributes nothing), and there is no /opt/nccl/build/lib at all.
ENV LD_LIBRARY_PATH="${EFA_PATH}/lib:${OPEN_MPI_PATH}/lib:${CUDA_HOME}/lib64:/opt/amazon/ofi-nccl/lib:/usr/local/lib:/lib/x86_64-linux-gnu:/usr/local/nvidia/lib" \
    PATH="${EFA_PATH}/bin:${OPEN_MPI_PATH}/bin:${CUDA_HOME}/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=UTF-8 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    NVTE_FRAMEWORK=pytorch

# NOTE: the blueprint bakes NCCL_DEBUG=INFO and NCCL_SOCKET_IFNAME=^docker0
# into the image. We set NCCL vars in the sbatch instead, so the job -- not the
# image -- owns them. Rebuilding a 20GB image to flip a debug flag is no fun.

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl git \
    libcurl4-openssl-dev libssl-dev libnuma1 libnuma-dev libibverbs-dev \
    libtool autoconf pkg-config libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# --- Harvest the accelerator stack from the DLC ----------------------------
COPY --from=dlc /usr/local/cuda /usr/local/cuda

# EFA userspace + the aws-ofi-nccl plugin. This plugin is what lets NCCL speak
# libfabric/EFA instead of falling back to TCP sockets.
COPY --from=dlc /opt/amazon/efa /opt/amazon/efa
COPY --from=dlc /opt/amazon/openmpi /opt/amazon/openmpi
COPY --from=dlc /opt/amazon/ofi-nccl /opt/amazon/ofi-nccl

# CRITICAL, and NOT in the upstream blueprint: also take the DLC's rdma-core
# libraries. The blueprint copies only /opt/amazon/efa and relies on the base
# image's system rdma-core, but the two are NOT compatible:
#
#   slurmd base (Ubuntu 24.04) : libefa.so.1.3.50.0   <- rdma-core 50, stock
#   DLC (AWS rdma-core fork)   : libefa.so.1.4.59.amzn0
#
# The DLC's libfabric.so.1 is linked against symbol version EFA_1.4, which the
# stock Ubuntu libefa simply does not export. Result at runtime:
#   fi_info: /lib/x86_64-linux-gnu/libefa.so.1: version `EFA_1.4' not found
#            (required by /opt/amazon/efa/lib/libfabric.so.1)
# EFA is then completely unusable and NCCL falls back to TCP.
#
# `apt install libibverbs-dev` (which the blueprint does) makes this WORSE, not
# better: it pulls the stock Ubuntu version in and wins. So these copies must
# come AFTER that apt layer, which they do.
COPY --from=dlc /usr/lib/x86_64-linux-gnu/libefa.so* /usr/lib/x86_64-linux-gnu/
COPY --from=dlc /usr/lib/x86_64-linux-gnu/libibverbs.so* /usr/lib/x86_64-linux-gnu/
COPY --from=dlc /usr/lib/x86_64-linux-gnu/librdmacm.so* /usr/lib/x86_64-linux-gnu/
# The provider plugins libibverbs dlopen()s at runtime -- must match the above.
COPY --from=dlc /usr/lib/x86_64-linux-gnu/libibverbs /usr/lib/x86_64-linux-gnu/libibverbs
# Docker COPY dereferences symlinks, so libefa.so.1 / libibverbs.so.1 /
# librdmacm.so.1 arrive as REGULAR FILES rather than links to their versioned
# names. Functionally fine, but ldconfig complains ("... is not a symbolic
# link") on every invocation. Restore the conventional layout so ldconfig is
# quiet and the SONAME chain looks the way tooling expects.
RUN set -eux; \
    cd /usr/lib/x86_64-linux-gnu; \
    for lib in libefa libibverbs librdmacm; do \
      if [ -f "${lib}.so.1" ] && [ ! -L "${lib}.so.1" ]; then \
        real="$(ls ${lib}.so.1.* 2>/dev/null | head -1 || true)"; \
        if [ -z "$real" ]; then real="${lib}.so.1.real"; mv "${lib}.so.1" "$real"; fi; \
        ln -sf "$real" "${lib}.so.1"; \
      fi; \
    done; \
    ldconfig; \
    echo "--- rdma-core symbol versions now available ---"; \
    objdump -T libefa.so.1 | grep -o 'EFA_1\.[0-9]' | sort -u | tr '\n' ' '; echo

# NCCL itself. IMPORTANT: the blueprint copies /usr/local/lib/libnccl*, but in
# DLC 2.9.0 that path DOES NOT EXIST -- the COPY silently matches nothing and you
# end up with no NCCL and a broken LD_PRELOAD. Verified real locations:
#   /usr/local/cuda-13.0/targets/x86_64-linux/lib/libnccl.so.2   (2.27.7)
#   /usr/local/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
# The CUDA one comes along inside /usr/local/cuda above; symlink it into
# /usr/local/lib so LD_PRELOAD=/usr/local/lib/libnccl.so.2 resolves, matching
# the path the sbatch scripts use.
RUN set -eux; \
    src="$(find /usr/local/cuda/targets -name 'libnccl.so.2*' -type f | head -1)"; \
    test -n "$src"; \
    ln -sf "$src" /usr/local/lib/libnccl.so.2; \
    ln -sf "$src" /usr/local/lib/libnccl.so; \
    ldconfig; \
    ls -la /usr/local/lib/libnccl*

# The DLC's NCCL defaults (NCCL_DEBUG=INFO, NCCL_SOCKET_IFNAME=^docker0,lo).
# We override both per-job in the sbatch, so this is just a sane baseline.
COPY --from=dlc /etc/nccl.conf /etc/nccl.conf

# CHANGED(4): do NOT re-wrap the DLC's mpirun.
#
# The blueprint does `mv mpirun mpirun.real` then writes a wrapper calling
# mpirun.real. But the DLC ALREADY ships mpirun as exactly that wrapper, so the
# mv renames the WRAPPER to mpirun.real and the new wrapper then calls itself:
#
#   mpirun      -> #!/bin/bash  .../mpirun.real --allow-run-as-root "$@"
#   mpirun.real -> #!/bin/bash  .../mpirun.real --allow-run-as-root "$@"   <-- loop
#
# That is the real cause of "mpirun hangs in the pod": it forks itself forever,
# logging `bash: warning: shell level (1000) too high`. No error, no timeout --
# the job just holds its allocation. We keep the DLC's wrapper untouched.
#
# We still want the MCA defaults, and they belong in a file the DLC does not own.
RUN echo "hwloc_base_binding_policy = none" >> ${OPEN_MPI_PATH}/etc/openmpi-mca-params.conf \
    && echo "rmaps_base_mapping_policy = slot" >> ${OPEN_MPI_PATH}/etc/openmpi-mca-params.conf \
    && head -3 ${OPEN_MPI_PATH}/bin/mpirun

# --- CHANGED(5): MPI that Slurm can actually bootstrap ----------------------
# srun launches MPI via Slurm's mpi_pmix_v5 plugin, which dlopen()s libpmix.so.2.
# The DLC's OpenMPI 4.1.7 (/opt/amazon/openmpi) was configured '--with-sge' and
# WITHOUT --with-pmi/--with-pmix, so srun can NEVER bootstrap it -- MPI_Init
# aborts on a NULL communicator. Ubuntu's OpenMPI 4.1.6 IS built
# '--with-pmix=... --with-slurm', so that is the one we build MPI programs
# against. It ships libs but no headers until libopenmpi-dev is added.
#
# NOTE the layout: headers/libs live in /usr/lib/x86_64-linux-gnu/openmpi, but
# the compiler wrapper is /usr/bin/mpicc.openmpi (an opal_wrapper symlink) --
# there is NO $MPI_HOME/bin/mpicc. Pointing nccl-tests at MPI_HOME alone fails
# with "mpi.h: No such file or directory"; it needs CUSTOM_MPI_WRAPPER too.
# CAUTION on the assertion below: opal_wrapper (which mpicc.openmpi symlinks to)
# derives its prefix from whichever libopen-pal it LOADS, not from its own path.
# This image's default LD_LIBRARY_PATH puts ${OPEN_MPI_PATH}/lib first, so a bare
# `mpicc.openmpi` resolves libopen-pal to the DLC's and then looks for its config
# at /opt/amazon/openmpi/share/openmpi/mpicc.openmpi-wrapper-data.txt -- which
# does not exist, giving "Error parsing data file mpicc.openmpi: Not found".
# That is NOT a broken install; it is the wrong libopen-pal. The build job puts
# the system lib dir first (see nccl-tests-build.sbatch) and it works. We do the
# same here so the assertion tests the real configuration.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/* \
    && test -f /usr/lib/x86_64-linux-gnu/openmpi/include/mpi.h \
    && LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/openmpi/lib \
       /usr/bin/mpicc.openmpi --showme:version \
    && LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/openmpi/lib \
       /usr/bin/mpicc.openmpi --showme:compile

# --- Harvest Python (with torch et al. already installed) ------------------
COPY --from=dlc /usr/local/bin/python${PYTHON_SHORT_VERSION}* /usr/local/bin/
COPY --from=dlc /usr/local/lib/python${PYTHON_SHORT_VERSION} /usr/local/lib/python${PYTHON_SHORT_VERSION}
COPY --from=dlc /usr/local/lib/libpython${PYTHON_SHORT_VERSION}* /usr/local/lib/
COPY --from=dlc /usr/local/include/python${PYTHON_SHORT_VERSION}* /usr/local/include/

# The slurmd base has its own python3; point it at the DLC's.
RUN rm -f /usr/local/bin/python3 /usr/local/bin/python && \
    ln -s /usr/local/bin/python${PYTHON_SHORT_VERSION} /usr/local/bin/python3 && \
    ln -s /usr/local/bin/python${PYTHON_SHORT_VERSION} /usr/local/bin/python

# --- CHANGED(2): the training libraries, at versions our train.py needs ----
# The blueprint pins transformers==4.37.2 / datasets==2.17.1, which PREDATE
# both APIs our train.py uses:
#   * SFTConfig(max_length=...)      -> TRL >=1.0 renamed max_seq_length
#   * SFTTrainer(processing_class=)  -> needs transformers >=4.45
# Pinning them too old is exactly the "SFTConfig got unexpected kwarg" failure
# we already debugged on the EC2 build. Install the real set instead.
RUN /usr/local/bin/python3 -m pip install --no-cache-dir \
    "transformers>=4.45" \
    "datasets>=3.0" \
    "peft>=0.13" \
    "trl>=0.11" \
    "accelerate>=1.0"

# Belt-and-braces: prove the imports resolve at BUILD time, not 20 minutes
# into a GPU job. A broken image fails here, for free.
RUN /usr/local/bin/python3 - <<'PY'
import torch, transformers, trl, peft, datasets, accelerate, inspect
from trl import SFTConfig, SFTTrainer
print("torch       ", torch.__version__)
print("cuda        ", torch.version.cuda)
print("transformers", transformers.__version__)
print("trl         ", trl.__version__)
print("peft        ", peft.__version__)
print("datasets    ", datasets.__version__)
print("accelerate  ", accelerate.__version__)
# The two APIs the blueprint's pins would have broken:
assert "max_length" in inspect.signature(SFTConfig.__init__).parameters, "SFTConfig lacks max_length"
assert "processing_class" in inspect.signature(SFTTrainer.__init__).parameters, "SFTTrainer lacks processing_class"
print("API check OK: SFTConfig.max_length + SFTTrainer.processing_class present")
PY

RUN rm -f /usr/local/lib/python${PYTHON_SHORT_VERSION}/site-packages/typing.py

# --- SSH: Slurm needs node-to-node reachability ---------------------------
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client openssh-server \
    && mkdir -p /var/run/sshd \
    && cat /etc/ssh/ssh_config | grep -v StrictHostKeyChecking > /etc/ssh/ssh_config.new \
    && echo "    StrictHostKeyChecking no" >> /etc/ssh/ssh_config.new \
    && mv /etc/ssh/ssh_config.new /etc/ssh/ssh_config \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

RUN mkdir -p /var/run/sshd \
    && sed 's@session\s*required\s*pam_loginuid.so@session optional pam_loginuid.so@g' -i /etc/pam.d/sshd

RUN rm -rf /root/.ssh/ \
    && mkdir -p /root/.ssh/ \
    && ssh-keygen -q -t rsa -N '' -f /root/.ssh/id_rsa \
    && cp /root/.ssh/id_rsa.pub /root/.ssh/authorized_keys \
    && printf "Host *\n StrictHostKeyChecking no\n" >> /root/.ssh/config

# CHANGED(3): we DROP the blueprint's `WORKDIR /home` and inherit the slurmd
# base image's own WorkingDir (/tmp/) instead of setting our own.
#
# It is tempting to point WORKDIR at /shared since that's where jobs live. Don't:
# that puts the long-running slurmd daemon's cwd on a network filesystem, and a
# daemon whose cwd is on EFS/NFS can block in uninterruptible IO if the mount
# has a bad moment. The base image uses local /tmp for exactly this reason.
#
# It changes nothing for jobs: we submit with `cd /shared && sbatch ...`, so
# Slurm records /shared as the job's working directory, and the sbatch scripts
# use absolute paths regardless. The image WORKDIR never enters the picture.

# ---------------------------------------------------------------------------
# FINAL GATE: prove the accelerator plumbing resolves in the FINISHED image.
#
# This is deliberately the LAST layer. It has to run after every apt-get above,
# because installing almost anything can pull stock Ubuntu rdma-core back in and
# silently shadow the AWS libefa we copied -- which is exactly how EFA breaks.
#
# Each check corresponds to a real defect found while porting the upstream
# blueprint, and every one of them fails SILENTLY at runtime (job runs, just at
# TCP speed) rather than crashing. Asserting here converts all of them into a
# failed build, which is free.
# ---------------------------------------------------------------------------
RUN set -eux; \
    echo "--- NCCL that LD_PRELOAD will load ---"; \
    test -e /usr/local/lib/libnccl.so.2; \
    readlink -f /usr/local/lib/libnccl.so.2; \
    echo "--- aws-ofi-nccl plugin present ---"; \
    test -e /opt/amazon/ofi-nccl/lib/libnccl-net.so; \
    echo "--- rdma-core must export EFA_1.4 (the AWS build, not stock Ubuntu) ---"; \
    # Assert the SYMBOL VERSION, not the filename. Docker's COPY dereferences
    # symlinks, so libefa.so.1 lands as a regular file rather than a link to
    # libefa.so.1.4.59.amzn0 -- a filename/readlink check would fail here even
    # though the bytes are correct. The symbol is what libfabric binds to and
    # therefore the only thing worth asserting.
    objdump -T /usr/lib/x86_64-linux-gnu/libefa.so.1 | grep -q 'EFA_1\.4'; \
    objdump -T /usr/lib/x86_64-linux-gnu/libibverbs.so.1 | grep -q 'IBVERBS_1\.'; \
    echo "--- libfabric loads and enumerates providers ---"; \
    test -x /opt/amazon/efa/bin/fi_info; \
    LD_LIBRARY_PATH=/opt/amazon/efa/lib /opt/amazon/efa/bin/fi_info --version; \
    echo "--- torch links against the preloaded NCCL ---"; \
    LD_PRELOAD=/usr/local/lib/libnccl.so.2 /usr/local/bin/python3 -c \
      "import torch; print('torch', torch.__version__, 'nccl', torch.cuda.nccl.version())"; \
    echo "--- MPI: Slurm's pmix plugin, and an MPI it can bootstrap ---"; \
    test -e /usr/lib/x86_64-linux-gnu/slurm/mpi_pmix_v5.so; \
    test -f /usr/lib/x86_64-linux-gnu/openmpi/include/mpi.h; \
    # The wrapper must resolve to the SYSTEM OpenMPI. If it names /opt/amazon/openmpi
    # then nccl-tests would link the MPI that has no PMI, and srun could never
    # bootstrap it -- a failure that only surfaces later, inside MPI_Init.
    LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/openmpi/lib \
      /usr/bin/mpicc.openmpi --showme:compile | grep -q '/usr/lib/x86_64-linux-gnu/openmpi/include'; \
    # And mpirun must NOT be self-referential. The DLC ships mpirun as a wrapper
    # calling mpirun.real, where mpirun.real is a symlink to the real orterun
    # binary. If a build re-wraps mpirun, mpirun.real ends up calling itself and
    # every mpirun invocation recurses until it dies. Assert the symlink survives.
    test -L /opt/amazon/openmpi/bin/mpirun.real; \
    test "$(readlink /opt/amazon/openmpi/bin/mpirun.real)" = "orterun"; \
    echo "ACCELERATOR STACK OK"
