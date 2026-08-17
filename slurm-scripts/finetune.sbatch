#!/bin/bash
#SBATCH --job-name=finetune
#SBATCH --nodes=2                 # 2 slurmd PODS -> exercises INTER-node NCCL (EFA)
#SBATCH --ntasks-per-node=1       # ONE task per node; torchrun spawns the GPU workers
#SBATCH --gres=gpu:4              # 4 GPUs/node (g6.12xlarge) -> exercises INTRA-node NCCL
#SBATCH --exclusive
#SBATCH --output=/shared/logs/%x-%j.out
#SBATCH --time=04:00:00          # the real run; raise if you extend max_steps
# Result: 2 nodes x 4 GPUs = 8 ranks, same topology as the EC2 build.
# Intra-node ranks talk over PCIe; inter-node ranks over EFA.

# ===========================================================================
# PORTED FROM THE EC2 BUILD. Every delta from the original finetune.sbatch is
# marked CHANGED, with the reason. train.py itself needed ZERO changes.
# ===========================================================================

# --- Rendezvous -------------------------------------------------------------
# Unchanged: scontrol resolves the allocation's first node. Under Slinky the
# "hostnames" are pod names, but scontrol doesn't care and neither does c10d.
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

GPUS_PER_NODE=4

# --- EFA / RDMA fast path ---------------------------------------------------
export FI_PROVIDER=efa

# CHANGED: LD_LIBRARY_PATH. On EC2 the DLAMI put these on the host. In the
# container they come from the DLC layers we copied in, plus the CUDA libs.
export LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:/opt/amazon/openmpi/lib:/usr/local/cuda/lib64:/usr/local/lib:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"

# CHANGED (added): force PyTorch to load the CUDA-shipped NCCL rather than the
# copy bundled inside the torch wheel, so the aws-ofi-nccl plugin is actually
# picked up. Without this you can silently run a NCCL that has no idea the
# plugin exists: EFA never engages, you get TCP throughput, and there is no
# error message anywhere.
# The blueprint sets the same variable, but its image copies libnccl from
# /usr/local/lib -- a path that does NOT exist in DLC 2.9.0, so the COPY matches
# nothing and this preload would fail. Our Dockerfile symlinks the real
# libnccl.so.2 (from /usr/local/cuda/targets/...) to this path and asserts it at
# build time.
export LD_PRELOAD="/usr/local/lib/libnccl.so.2"

# Unchanged: L4 has NO GPUDirect RDMA. Data stages through host RAM.
# Setting =1 on g6 errors out. (GPUDirect is p4d/p5 territory.)
export FI_EFA_USE_DEVICE_RDMA=0
export NCCL_PROTO=simple

# Unchanged, and STILL REQUIRED -- this is the single most valuable line we
# carried over. The 4 local L4s have no NVLink, so NCCL uses PCIe P2P
# intra-node. On a VM, PCI ACS redirects that traffic in a way that HANGS the
# first collective: NCCL init completes, then all GPUs sit at 0% util forever
# in futex_wait, with no error. You cannot disable ACS on a VM.
# It would have been tempting to assume containers changed this. They don't:
# it's the same PCIe topology on the same hypervisor.
export NCCL_P2P_DISABLE=1

# CHANGED: the interface name. On EC2 this was the host NIC `enp39s0`, which
# does not exist inside a pod -- the pod sees `eth0`. Using the exclusion form
# instead of naming eth0 explicitly survives interface renames.
export NCCL_SOCKET_IFNAME="^lo,docker"
export GLOO_SOCKET_IFNAME=eth0

export NCCL_DEBUG=INFO
# Look for "NET/OFI ... Selected provider is efa" in the log. If you instead
# see "NET/Socket", EFA did not engage -- check LD_PRELOAD and the EFA resource
# request in slurm-values.yaml.

# --- HuggingFace -----------------------------------------------------------
export HF_TOKEN=${HF_TOKEN:-}      # Qwen3-4B is ungated; only needed if you switch models
# CHANGED: /scratch (hand-rolled NFS) -> /shared (EFS). Same purpose: one cache
# every node reuses, so the 8GB model downloads exactly once.
export HF_HOME=/shared/hf-cache

# --- Job env ---------------------------------------------------------------
export MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B}"
export OUTPUT_DIR="${OUTPUT_DIR:-/shared/lora-out}"
export N_EXAMPLES="${N_EXAMPLES:-2000}"

mkdir -p /shared/logs "$OUTPUT_DIR" "$HF_HOME"

# --- Diagnostics before the run --------------------------------------------
# Cheap, and it turns "the job hung" into "the job hung AND here is the state
# it started from". Worth its 2 seconds every single time.
echo "=== Job ${SLURM_JOB_ID} on ${SLURM_JOB_NUM_NODES} nodes ==="
echo "Nodelist : ${SLURM_JOB_NODELIST}"
echo "Master   : ${MASTER_ADDR}:${MASTER_PORT}"
srun --ntasks-per-node=1 bash -c '
  echo "[$(hostname)] GPUs visible: $(nvidia-smi -L | wc -l)"
  echo "[$(hostname)] EFA devices : $(LD_LIBRARY_PATH=/opt/amazon/efa/lib /opt/amazon/efa/bin/fi_info -p efa 2>/dev/null | grep -c "provider: efa")"
'
echo "==========================================="

# --- Launch ----------------------------------------------------------------
# Unchanged shape, and STILL using the module form rather than the `torchrun`
# binary. On EC2 the reason was that pip --user put torchrun in ~/.local/bin,
# absent from a non-login Slurm shell. In the container torchrun does exist on
# PATH, but the module form is immune to PATH either way, so there is no reason
# to change a line that already works.
srun python3 -m torch.distributed.run \
  --nnodes=$SLURM_JOB_NUM_NODES \
  --nproc_per_node=$GPUS_PER_NODE \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  /shared/train.py
