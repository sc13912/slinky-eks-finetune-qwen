#!/bin/bash
# Step 4 - prove the cluster works before spending GPU hours.
#
# Flat sequential checks. Each one prints what it found and says what you should
# see; YOU read the output and decide. No pass/fail bookkeeping, no loops -- so you
# can run any single command from this file by hand when something looks wrong.
set -uo pipefail

# Run from this script's own directory, for consistency with the other steps.
# (Read-only checks; no local files are read, but cwd-independence costs nothing.)
cd "$(dirname "$0")"

echo "############ context check ############"
# Confirm kubectl is pointed at the right cluster before touching anything --
# a stale context is an easy way to run commands against the wrong cluster.
aws eks update-kubeconfig --name slinky-qwen --region us-west-2
kubectl config current-context
echo "(must be .../cluster/slinky-qwen -- stop here if it is not)"
echo

echo "############ 4.1  every pod Running ############"
kubectl -n slurm get pods -o wide
echo "(expect slurmctld, slurm-login, slurm-restapi and 2x slurm-worker, all Running)"
echo

echo "############ 4.2  the two slurmd pods on two DIFFERENT nodes ############"
# If they land on the same node you get 8 GPUs of GRES on one box and inter-node
# NCCL is never exercised -- the job would "pass" while testing half of what
# matters.
kubectl -n slurm get pods -l app.kubernetes.io/name=slurmd \
  -o custom-columns=POD:.metadata.name,NODE:.spec.nodeName,STATUS:.status.phase
echo "(the two NODE values must differ)"
echo

echo "############ 4.3  name the login and worker pods for the checks below ############"
kubectl -n slurm get pods -l app.kubernetes.io/name=login -o name
kubectl -n slurm get pods -l app.kubernetes.io/name=slurmd -o name
LOGIN=$(kubectl -n slurm get pod -l app.kubernetes.io/name=login -o jsonpath='{.items[0].metadata.name}')
WORKER=$(kubectl -n slurm get pod -l app.kubernetes.io/name=slurmd -o jsonpath='{.items[0].metadata.name}')
# Prefer the label, fall back to the StatefulSet's stable name. The label is what
# every other lookup here uses; the fallback keeps this working if the chart's
# labels differ from what we expect.
CONTROLLER=$(kubectl -n slurm get pod -l app.kubernetes.io/name=slurmctld \
  -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
test -n "$CONTROLLER" || CONTROLLER=slurm-controller-0
echo "LOGIN=$LOGIN"
echo "WORKER=$WORKER"
echo "CONTROLLER=$CONTROLLER"
echo

echo "############ 4.4  sinfo - Slurm's own view of its nodes ############"
kubectl -n slurm exec $LOGIN -- sinfo -N -o "%N %t %C %G %m"
echo "(STATE must be idle, and GRES must read gpu:nvidia_l4:4 -- NOT (null).)"
echo
echo "--- if GRES says (null), these two are why ---"
echo "  1. GresTypes missing from slurm.conf: slurmctld silently discards all Gres"
kubectl -n slurm exec "$CONTROLLER" -c slurmctld -- grep -i grestypes /etc/slurm/slurm.conf
echo "  2. wrong type name: check what the hardware actually reports"
kubectl -n slurm exec "$WORKER" -c slurmd -- slurmd -C 2>&1 | grep -o "Gres=[^ ]*"
echo

echo "--- if anything above says drain or down, this tells you why ---"
kubectl -n slurm exec $LOGIN -- scontrol show node | grep -E "NodeName=|Reason=|Gres=" || true
echo
echo "--- DOWN+DYNAMIC_NORM after an image change is EXPECTED, not a failure ---"
# The operator cordons the Slurm node to drain the pod, and the replacement slurmd
# re-registers while that state is still on record. These are dynamic nodes
# (slurmd -Z), so the controller keeps the old registration. Nothing will schedule
# until you clear it -- sbatch just sits in PENDING with no stated reason.
echo "  fix:  kubectl -n slurm exec $LOGIN -- scontrol update nodename=slinky-0,slinky-1 state=resume"
echo

echo "############ 4.5  GPUs visible inside the worker pod ############"
kubectl -n slurm exec $WORKER -- nvidia-smi -L
echo "(expect 4x NVIDIA L4)"
echo

echo "############ 4.6  EFA present in the worker pod ############"
# The pod-level version of the bare-EC2 trap "the instance supports EFA but was
# launched without it". If EFA is not really here, NCCL silently drops to TCP and
# you just get mysteriously bad throughput with no error.
kubectl -n slurm exec $WORKER -- ls -la /dev/infiniband
echo
kubectl -n slurm exec $WORKER -- bash -c 'LD_LIBRARY_PATH=/opt/amazon/efa/lib fi_info -p efa | head -12'
echo "(expect 'provider: efa' entries. Anything else means EFA did not attach)"
echo

echo "############ 4.7  /shared is genuinely shared ############"
# Write from the login pod, read from a worker pod. Anything less is not proof.
kubectl -n slurm exec $LOGIN -- bash -c 'echo shared-ok > /shared/.check'
kubectl -n slurm exec $WORKER -- cat /shared/.check
echo "(must print 'shared-ok' -- written by login, read by worker)"
echo
kubectl -n slurm exec $LOGIN -- df -h /shared
echo

echo "############ 4.8  the scheduler will allocate 2 nodes x 4 GPUs ############"
# --test-only asks "would this run?" and exits without occupying a GPU. This is the
# exact allocation shape the real job needs, so it is the last gate worth having.
kubectl -n slurm exec $LOGIN -- sbatch --test-only --nodes=2 --gres=gpu:4 \
  --ntasks-per-node=1 --wrap="true"
echo "(expect 'allocation success' or 'Job N to start at ...')"
echo

echo "############ 4.9  MPI is bootstrappable (only needed for the nccl-tests runs) ############"
# The fine-tune does NOT need this -- torchrun uses its own c10d rendezvous. But the
# nccl-tests benchmarks do, and every failure mode here is silent or misleading, so
# check it before spending a GPU-hour on a run that measures nothing.
echo "--- does Slurm offer the pmix plugin? ---"
kubectl -n slurm exec $LOGIN -- srun --mpi=list
echo "(must list 'pmix'. That is what bootstraps MPI_Init.)"
echo
echo "--- the system OpenMPI: built --with-pmix, so srun CAN launch it ---"
kubectl -n slurm exec "$WORKER" -c slurmd -- ls /usr/lib/x86_64-linux-gnu/openmpi/include/mpi.h
echo
echo "--- and the wrapper must resolve to the SYSTEM mpi, not /opt/amazon/openmpi ---"
# opal_wrapper takes its prefix from whichever libopen-pal it LOADS, so the lib path
# has to come first or this dies with "Error parsing data file mpicc.openmpi".
kubectl -n slurm exec "$WORKER" -c slurmd -- bash -c \
  'LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/openmpi/lib /usr/bin/mpicc.openmpi --showme:compile'
echo "(must print -I/usr/lib/x86_64-linux-gnu/openmpi/include. If it names"
echo " /opt/amazon/openmpi, a build would link the MPI Slurm cannot bootstrap.)"
echo

echo "############ done ############"
echo "If every block above looked right: stage the job files onto /shared, then"
echo "ssh into the login node and:  cd /shared && sbatch sanity.sbatch"
