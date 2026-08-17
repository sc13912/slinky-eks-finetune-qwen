#!/bin/bash
#SBATCH --job-name=nccl-tests-build
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=/shared/logs/%x-%j.out
#SBATCH --time=00:30:00          # a clone + nvcc build, not a long job
# ---------------------------------------------------------------------------
# Build NVIDIA nccl-tests ONCE, onto /shared, so both nodes can run it.
#
# WHY A JOB AND NOT A ONE-LINER: nvcc needs a GPU visible, and running it as a
# Slurm job means it builds in the exact same image and environment the
# benchmark will run in. One node is enough -- /shared is EFS, so the binaries
# appear on both.
#
# We do NOT compile NCCL itself: the DLC's NCCL 2.27.7 is what our jobs already
# use, and nccl.h + libnccl.so are already under /usr/local/cuda.
# ---------------------------------------------------------------------------
set -euo pipefail

export CUDA_HOME=/usr/local/cuda

# --- WHICH MPI, AND WHY ------------------------------------------------------
# Two OpenMPIs live in this image and only one can be launched by Slurm:
#
#   /opt/amazon/openmpi        (DLC, 4.1.7)  configured '--with-sge', NO pmi/pmix
#                                            -> srun can NEVER bootstrap it
#   /usr/lib/x86_64-linux-gnu/openmpi (Ubuntu, 4.1.6) '--with-pmix --with-slurm'
#                                            -> srun --mpi=pmix works
#
# So we build against the SYSTEM one. Its layout is the trap: headers and libs
# are under $SYS, but there is NO $SYS/bin/mpicc -- the wrapper lives at
# /usr/bin/mpicc.openmpi. Passing MPI_HOME alone gives
# "fatal error: mpi.h: No such file or directory", which reads like a missing
# package but is really a wrong path. Hence CUSTOM_MPI_WRAPPER.
# CHECKED on this image: /opt/amazon holds only efa, ofi-nccl and openmpi.
# Some EFA-installer layouts also ship a PMIx-enabled OpenMPI alongside these,
# which would be a tidier launcher than the Ubuntu one below -- so if you change
# base image, run `ls /opt/amazon` before assuming this file's choice is right.
SYS=/usr/lib/x86_64-linux-gnu/openmpi
export PATH=$CUDA_HOME/bin:${PATH:-}

# $SYS/lib MUST come first, and not only so the right libmpi gets linked:
# mpicc.openmpi is a symlink to opal_wrapper, which derives its prefix from
# whichever libopen-pal it LOADS. The image's default LD_LIBRARY_PATH puts
# /opt/amazon/openmpi/lib first, so the wrapper would hunt for its config at
# /opt/amazon/openmpi/share/openmpi/mpicc.openmpi-wrapper-data.txt and die with
# "Error parsing data file mpicc.openmpi: Not found" -- which reads like a broken
# MPI install but is really just the wrong libopen-pal on the path.
export LD_LIBRARY_PATH=$SYS/lib:$CUDA_HOME/lib64:/usr/local/lib:${LD_LIBRARY_PATH:-}

echo "=== toolchain ==="
nvcc --version | tail -2
/usr/bin/mpicc.openmpi --showme:version 2>&1 | head -1
# Prove the wrapper resolves to the SYSTEM MPI's headers BEFORE building. If this
# prints /opt/amazon/openmpi, stop: the build would link the MPI that Slurm
# cannot bootstrap, and the failure would only surface later, inside PMIx.
/usr/bin/mpicc.openmpi --showme:compile 2>&1 | head -1
echo "nccl.h : $(ls -la $CUDA_HOME/include/nccl.h)"
echo "libnccl: $(readlink -f /usr/local/lib/libnccl.so.2)"
echo

echo "=== clone nccl-tests onto /shared ==="
rm -rf /shared/nccl-tests
git clone --depth 1 https://github.com/NVIDIA/nccl-tests.git /shared/nccl-tests
cd /shared/nccl-tests
git log -1 --format='  %h %s'
echo

# L4 is sm_89. Build for it natively AND keep PTX so the binaries still run if
# the lab moves to a different GPU.
GENCODE="-gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_89,code=compute_89"

echo "=== build MPI=1 (the one we actually run) ==="
# MPI=1 is what puts all 8 ranks in ONE communicator. Without it every rank
# forms its own 1-rank comm and reports busbw 0.00 while exiting 0.
make -j"$(nproc)" MPI=1 \
  MPI_HOME=$SYS \
  CUSTOM_MPI_WRAPPER=/usr/bin/mpicc.openmpi \
  CUDA_HOME=$CUDA_HOME NCCL_HOME=$CUDA_HOME \
  NVCC_GENCODE="$GENCODE"
mkdir -p /shared/nccl-tests/build-mpi
cp /shared/nccl-tests/build/*_perf /shared/nccl-tests/build-mpi/
echo

echo "=== what we built ==="
ls /shared/nccl-tests/build-mpi/ | tr '\n' ' '; echo
echo
echo "--- sanity: it MUST link the system libmpi, not /opt/amazon/openmpi ---"
ldd /shared/nccl-tests/build-mpi/all_reduce_perf | grep -E "libmpi|libnccl"
echo
echo "Binaries ready. Next in the sequence:"
echo "  sbatch nccl-allreduce.sbatch     # benchmark all_reduce"
echo "  sbatch nccl-allgather.sbatch     # then all_gather"
echo "  sbatch finetune.sbatch           # then the real job"
