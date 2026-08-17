#!/bin/bash
#SBATCH --job-name=sanity
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --output=/shared/logs/%x-%j.out
#SBATCH --time=00:20:00          # smoke test; if it has not finished in 20 min it is hung
# ---------------------------------------------------------------------------
# Run this BEFORE finetune.sbatch.
#
# It does an 8-rank NCCL all_reduce with the exact same env as the real job.
# Two minutes here saves you from discovering a transport problem 20 minutes
# into a training run -- which is precisely how the EC2 build went wrong the
# first time (NCCL init succeeded, then all 8 GPUs sat at 0% forever).
#
# IMPORTANT LESSON CARRIED OVER: on the EC2 build a SMALL all_reduce PASSED
# while real training hung, because a tiny tensor didn't stress PCIe P2P.
# So this test uses a deliberately LARGE tensor (256MB) and runs the collective
# in a loop, which does reproduce the hang when NCCL_P2P_DISABLE is missing.
# ---------------------------------------------------------------------------
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29501
GPUS_PER_NODE=4

export FI_PROVIDER=efa
export LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:/opt/amazon/openmpi/lib:/usr/local/cuda/lib64:/usr/local/lib:/usr/local/nvidia/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="/usr/local/lib/libnccl.so.2"
export FI_EFA_USE_DEVICE_RDMA=0
export NCCL_PROTO=simple
export NCCL_P2P_DISABLE=1
export NCCL_SOCKET_IFNAME="^lo,docker"
export GLOO_SOCKET_IFNAME=eth0
export NCCL_DEBUG=INFO

mkdir -p /shared/logs

echo "=== Per-node hardware ==="
srun --ntasks-per-node=1 bash -c '
  echo "[$(hostname)]"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
  echo "  EFA: $(LD_LIBRARY_PATH=/opt/amazon/efa/lib /opt/amazon/efa/bin/fi_info -p efa 2>/dev/null | grep -c "provider: efa") provider entries"
  echo "  shm: $(df -h /dev/shm | tail -1 | awk "{print \$2}")"
'

echo
echo "=== 8-rank NCCL all_reduce (256MB x 20 iters) ==="
srun python3 -m torch.distributed.run \
  --nnodes=$SLURM_JOB_NUM_NODES \
  --nproc_per_node=$GPUS_PER_NODE \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
  /shared/nccl_test.py

echo
echo "Fabric is correct. Next in the recommended sequence:"
echo "  sbatch nccl-tests-build.sbatch   # then nccl-allreduce / nccl-allgather -- benchmark the fabric"
echo "  sbatch finetune.sbatch           # or skip the benchmark and go straight to the real job"
