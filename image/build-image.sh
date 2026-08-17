#!/bin/bash
# Build the slurmd+PyTorch image and push it to ECR. ~20 min first time.
#
# Slinky runs slurmd ITSELF as the container -- there's no per-job container
# runtime (no Enroot/Pyxis, no `srun --container-image`). So torch, CUDA, EFA and
# the training libs all have to be inside the slurmd image. The DLC has the
# accelerator stack but no slurmd; the Slinky image has slurmd but no torch.
# Hence a two-stage build. See Dockerfile.
#
# DISK: the DLC base unpacks to 27GB. With --push (no local export) you need
# ~40GB free; --load would need ~70GB. Measured, not guessed.
set -euo pipefail

# Run from this script's own directory: everything below refers to cluster.yaml,
# the .yaml.in templates and the sbatch files by bare relative path.
cd "$(dirname "$0")"

REGION=us-west-2
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REPO=dlc-slurmd-qwen
TAG=26.05.2-torch2.9-cu130-mpi
IMAGE=${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com/${REPO}:${TAG}

echo "Free disk: $(df -h /var/lib/docker | tail -1 | awk '{print $4}') (need ~40GB)"
echo

# The DLC lives in AWS's public account in us-east-1, wherever you deploy.
echo "=== Logging in to the DLC registry ==="
aws ecr get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin 763104351884.dkr.ecr.us-east-1.amazonaws.com

echo
echo "=== Creating our ECR repo (fine if it exists) ==="
aws ecr create-repository --repository-name $REPO --region $REGION \
  --image-scanning-configuration scanOnPush=true --no-cli-pager 2>/dev/null \
  || echo "already exists"

aws ecr get-login-password --region $REGION \
  | docker login --username AWS --password-stdin ${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com

echo
echo "=== Building + pushing ${IMAGE} ==="
# --push, not --load: --load also exports a full copy into the local docker
# daemon, which needs a third ~25GB on disk and fails with "no space left on
# device" AFTER a successful 12-minute build. Ask me how I know.
docker buildx build --platform linux/amd64 --progress plain \
  -t "$IMAGE" -f Dockerfile --push .

echo
echo "=== Confirming it landed in ECR ==="
# || BYTES="" matters: a missing tag makes describe-images exit non-zero, and under
# set -e that kills the script here -- before the explicit check below can print
# anything useful. Let the check own the failure.
BYTES=$(aws ecr describe-images --repository-name $REPO --image-ids imageTag=$TAG \
  --region $REGION --query 'imageDetails[0].imageSizeInBytes' --output text 2>/dev/null) || BYTES=""
[[ -z "$BYTES" || "$BYTES" == "None" ]] && { echo "ERROR: not in ECR. Keeping local layers, do not prune."; exit 1; }
echo "  ${IMAGE}"
echo "  $(( BYTES / 1024 / 1024 ))MB"

echo
echo "=== Reclaiming build scratch (~25GB) ==="
# --push doesn't stop buildx keeping the 27GB base + layer cache. The image is
# safe in ECR now, and the DLC is re-pullable, so bin it.
docker buildx prune -af >/dev/null 2>&1 || true
docker image prune -af >/dev/null 2>&1 || true
echo "  free now: $(df -h / | tail -1 | awk '{print $4}')"

echo
echo "Next: alb-install.sh + efs-setup.sh, then install Slinky (see README / the blog)."
