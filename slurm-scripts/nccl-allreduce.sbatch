#!/bin/bash
#SBATCH --job-name=nccl-allreduce
#SBATCH --nodes=2                 # 2 nodes -> inter-node traffic rides EFA
#SBATCH --ntasks-per-node=4       # 4 ranks per node = 1 rank per GPU
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --output=/shared/logs/%x-%j.out
#SBATCH --time=00:30:00          # the full 8MB->2GB sweep takes ~2 min; 30 is generous
# ---------------------------------------------------------------------------
# The real NCCL benchmark: NVIDIA nccl-tests all_reduce_perf across 8 ranks
# (2 nodes x 4 L4), all in ONE communicator. This is what produces algbw/busbw
# numbers you can quote, unlike sanity.sbatch which only answers "does a
# collective complete".
#
# LAUNCHER: srun --mpi=pmix against nccl-tests built with MPI=1 against the
# SYSTEM OpenMPI. Getting here took four wrong turns, all worth recording:
#
#   1. mpirun             HANGS -- and NOT for an MPI reason. In the DLC, mpirun is
#                         ALREADY a wrapper script calling mpirun.real, and
#                         mpirun.real is a SYMLINK to orterun (the real binary).
#                         The blueprint then does `mv mpirun mpirun.real`, which
#                         overwrites that symlink with the wrapper -- so
#                         mpirun.real now calls itself, forever. Symptom is
#                         "bash: warning: shell level (1000) too high" and an
#                         allocation that never runs anything, with no error.
#                         FIXED in the Dockerfile by not re-wrapping; mpirun works
#                         now. We still use srun --mpi=pmix, which is SchedMD's
#                         recommendation and needs no host list.
#   2. srun --mpi=pmi2    Aborts in MPI_Init on a NULL communicator. The DLC's
#                         OpenMPI 4.1.7 was configured '--with-sge' and WITHOUT
#                         --with-pmi/--with-pmix, so Slurm cannot bootstrap it.
#                         Check: ompi_info | grep "Configure command line"
#   3. srun + MPI=0 build Runs and LOOKS like success -- but each rank builds its
#                         own 1-rank communicator: nranks 1, busbw 0.00. It
#                         measures nothing. The dangerous false pass.
#   4. wrong mpicc        Building against $MPI_HOME/bin/mpicc fails: that path
#                         does not exist for Ubuntu's OpenMPI. The wrapper is
#                         /usr/bin/mpicc.openmpi. Using the DLC's mpicc instead
#                         compiles, but links /opt/amazon/openmpi's libmpi -- the
#                         MPI srun cannot bootstrap. THAT is the fault. The
#                         "Framework: gds Component: shmem" line you see alongside
#                         is a harmless PMIx version warning (shmem was renamed
#                         shmem2 in PMIx 5.0.2); it is NOT the cause, and chasing
#                         it costs hours. See GETTING-STARTED Step 5.5.
#
# WHY PMIX WORKS: Slurm's mpi_pmix_v5.so dlopen()s libpmix.so.2, and Ubuntu's
# OpenMPI is built --with-pmix against that same library, so the two agree.
# Verify the plugin is offered:  srun --mpi=list
#
# NOTE ON EXPECTED NUMBERS: do not compare these to the DGX Spark results. That
# was 2 GB10s over 2x 100Gb RoCE with GPUDirect. This is 2 g6.12xlarge over EFA,
# and L4 has NO GPUDirect RDMA -- data stages through host RAM. Inter-node
# bandwidth here is a fraction of that, and that IS the expected result.
# ---------------------------------------------------------------------------
set -uo pipefail

# The SYSTEM OpenMPI. Its libs must precede /opt/amazon/openmpi's, or the
# binary loads the MPI that Slurm cannot bootstrap and PMIx fails obscurely.
SYS=/usr/lib/x86_64-linux-gnu/openmpi
export CUDA_HOME=/usr/local/cuda

export LD_LIBRARY_PATH="$SYS/lib:/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$CUDA_HOME/lib64:/usr/local/lib:/usr/local/nvidia/lib"
export LD_PRELOAD="/usr/local/lib/libnccl.so.2"

# --- EFA / RDMA fast path (identical to finetune.sbatch, deliberately) -------
# The benchmark must run under the SAME transport settings as the real training
# job, or the numbers describe a configuration you never actually use.
export FI_PROVIDER=efa
export FI_EFA_USE_DEVICE_RDMA=0   # L4 has no GPUDirect RDMA; 1 errors on g6
export NCCL_PROTO=simple

# STILL REQUIRED on g6/L4: no NVLink, so NCCL uses PCIe P2P intra-node, and
# EC2's PCI ACS hangs the first collective. Without this the benchmark hangs at
# 0% GPU util with no error -- exactly the bare-EC2 failure.
export NCCL_P2P_DISABLE=1

export NCCL_SOCKET_IFNAME="^lo,docker"
export NCCL_DEBUG=INFO            # we WANT the NET/OFI provider line in the log

echo "=== allocation ==="
echo "nodes : $SLURM_JOB_NODELIST"
echo "tasks : $SLURM_NTASKS ($SLURM_NTASKS_PER_NODE per node)"
echo

echo "=== per-node hardware ==="
# -N2 -n2 = one task per node. Without it srun inherits the job's 8 tasks and
# prints this 8 times. And fi_info needs the EFA lib path or it silently finds
# nothing -- which looks exactly like "EFA is missing" when it is present.
srun -N2 -n2 --ntasks-per-node=1 bash -c '
  echo "[$(hostname)] GPUs=$(nvidia-smi -L | wc -l) EFA=$(LD_LIBRARY_PATH=/opt/amazon/efa/lib /opt/amazon/efa/bin/fi_info -p efa 2>/dev/null | grep -c "provider: efa")"
'
echo

echo "=== all_reduce_perf: 8 ranks, 8MB -> 2GB, doubling ==="
# -b/-e/-f : min size, max size, multiplier per step
# -g 1     : ONE GPU per rank. With 8 ranks that is all 8 GPUs. This flag is the
#            easy one to get wrong -- `-g 4` would give 4 GPUs per rank and only
#            2 ranks, which benchmarks something else entirely.
# -c 1     : validate every result. A fast-but-wrong transport shows up as #wrong.
# -w 5/-n 20 : 5 warmup then 20 timed iterations. Warmups matter because L4 is
#            sm_89 and NCCL JITs some kernels on first use.
srun --export=ALL --mpi=pmix \
  /shared/nccl-tests/build-mpi/all_reduce_perf \
  -b 8M -e 2G -f 2 -g 1 -c 1 -w 5 -n 20

echo
echo "=== how to read the output ==="
echo "  nranks MUST be 8. If it says 1, you are running the MPI=0 build and"
echo "  measuring nothing."
echo "  algbw = payload / time. What your application sees."
echo "  busbw = algbw x 2(N-1)/N for all_reduce. What the wire sees; compare"
echo "          THIS against link speed, not algbw."
echo "  #wrong must be 0 on every row."
echo
echo "Confirm EFA carried it, not TCP (healthy run: ~17 efa lines, 0 socket lines):"
echo "  grep -c 'Selected provider is [e]fa' /shared/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
echo "  grep -cE 'NCCL INFO NET/[S]ocket' /shared/logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
echo
echo "Next: sbatch nccl-allgather.sbatch (same check, other collective),"
echo "      then the real job: sbatch finetune.sbatch"
