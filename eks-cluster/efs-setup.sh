#!/bin/bash
# EFS shared filesystem for the Slurm cluster: create the filesystem, a mount
# target in each node subnet, a gp3 StorageClass for the controller's state PVC,
# and the static /shared RWX PV+PVC that every pod mounts.
#
# WHY EFS (not FSx Lustre): the shared data here is the HF cache, the sbatch
# scripts and a ~47 MB adapter -- under 10 GB and latency-bound. Lustre has a
# ~1.2 TiB floor and pins you to one subnet; EFS is RWX across AZs and cheap.
#
# Edit REGION / CLUSTER for your setup. Needs gp3-storageclass.yaml and
# shared-volume.yaml.in alongside it. Run once, before you install Slinky.
set -euo pipefail
cd "$(dirname "$0")"

REGION=us-west-2
CLUSTER=slinky-qwen

echo "### confirm kubectl is pointed at this cluster ###"
aws eks update-kubeconfig --name "$CLUSTER" --region "$REGION"
kubectl config current-context
echo

echo "### cluster VPC + security group ###"
VPC=$(aws eks describe-cluster --name "$CLUSTER" --region "$REGION" \
  --query 'cluster.resourcesVpcConfig.vpcId' --output text)
SG=$(aws eks describe-cluster --name "$CLUSTER" --region "$REGION" \
  --query 'cluster.resourcesVpcConfig.clusterSecurityGroupId' --output text)
echo "VPC=$VPC  SG=$SG"
echo

echo "### create the EFS filesystem (idempotent on the creation token) ###"
aws efs describe-file-systems --region "$REGION" --creation-token "${CLUSTER}-shared" \
  --query 'FileSystems[0].FileSystemId' --output text 2>/dev/null | grep -q '^fs-' \
  && echo "(filesystem already exists, reusing it)" \
  || aws efs create-file-system --region "$REGION" \
    --creation-token "${CLUSTER}-shared" \
    --performance-mode generalPurpose --throughput-mode elastic --encrypted \
    --tags "Key=Name,Value=${CLUSTER}-shared" \
    --query '{id:FileSystemId,state:LifeCycleState}' --output table

EFS_ID=$(aws efs describe-file-systems --region "$REGION" \
  --creation-token "${CLUSTER}-shared" --query 'FileSystems[0].FileSystemId' --output text)
echo "EFS_ID=$EFS_ID"
aws efs wait file-system-available --file-system-id "$EFS_ID" --region "$REGION"
echo

echo "### a mount target in every private (internal-elb) subnet ###"
# One per subnet the pods might land in; the CSI mount needs a target in that AZ.
SUBNETS=$(aws ec2 describe-subnets --region "$REGION" \
  --filters "Name=vpc-id,Values=${VPC}" "Name=tag:kubernetes.io/role/internal-elb,Values=1" \
  --query 'Subnets[].SubnetId' --output text)
echo "SUBNETS=$SUBNETS"
for SUBNET in $SUBNETS; do
  aws efs describe-mount-targets --file-system-id "$EFS_ID" --region "$REGION" \
    --query "MountTargets[?SubnetId=='${SUBNET}'].MountTargetId" --output text | grep -q '^fsmt-' \
    && echo "  (mount target in $SUBNET already exists)" \
    || aws efs create-mount-target --file-system-id "$EFS_ID" --subnet-id "$SUBNET" \
       --security-groups "$SG" --region "$REGION" --query 'MountTargetId' --output text
done
echo

echo "### wait for the mount targets (no aws-cli waiter exists; a CSI mount fails while 'creating') ###"
sleep 60
aws efs describe-mount-targets --file-system-id "$EFS_ID" --region "$REGION" \
  --query 'MountTargets[].{id:MountTargetId,az:AvailabilityZoneName,state:LifeCycleState}' --output table
echo "(all must say 'available' -- if not, re-run the command above)"
echo

echo "### gp3 StorageClass (fresh EKS ships only gp2, whose in-tree provisioner is gone in 1.27+) ###"
kubectl apply -f gp3-storageclass.yaml
kubectl get sc
echo

echo "### the static /shared PV + PVC (one filesystem every pod sees identically) ###"
sed "s|__EFS_ID__|${EFS_ID}|g" shared-volume.yaml.in > shared-volume.yaml
kubectl apply -f shared-volume.yaml
kubectl -n slurm get pv,pvc
echo "(shared-pvc must be Bound)"
echo
echo "### done -- EFS_ID=$EFS_ID , /shared ready. Install Slinky next. ###"
