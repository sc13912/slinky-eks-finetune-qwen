#!/bin/bash
# Step 6 - tear it all down.
#
# Flat and sequential, in dependency order. Read it before you run it: this deletes
# the cluster, both node groups, and -- unless you pass --keep-efs -- the EFS
# holding your trained adapters.
#
# ORDER MATTERS: PVCs own real EBS volumes and the EFS mount targets hold the
# filesystem. Release those before eksctl tears the VPC down, or the VPC delete
# hangs on a dependency it cannot explain.
set -uo pipefail

# Run from this script's own directory, for consistency with the other steps.
# (This one reads no local files, but being cwd-independent costs nothing.)
cd "$(dirname "$0")"

REGION=us-west-2
CLUSTER=slinky-qwen

# --keep-efs keeps the filesystem holding your LoRA adapters and model cache.
# This USED to be "comment out block 6.5 by hand", while both README and the
# walkthrough already documented the flag -- so anyone following the docs passed
# --keep-efs, had it silently ignored, and lost their adapters. The flag is real
# now. Default (no argument) still deletes everything.
KEEP_EFS=no
test "${1:-}" != "--keep-efs" || KEEP_EFS=yes
echo "KEEP_EFS=$KEEP_EFS  (pass --keep-efs to preserve /shared and its contents)"
echo

echo "############ context check ############"
# Confirm kubectl is pointed at the right cluster before touching anything --
# a stale context is an easy way to run commands against the wrong cluster.
aws eks update-kubeconfig --name slinky-qwen --region us-west-2
kubectl config current-context
echo "(must be .../cluster/slinky-qwen -- stop here if it is not)"
echo

echo "############ 6.1  cancel anything still queued ############"
kubectl -n slurm get pods -l app.kubernetes.io/name=login
LOGIN=$(kubectl -n slurm get pod -l app.kubernetes.io/name=login -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
echo "LOGIN=$LOGIN"
kubectl -n slurm exec $LOGIN -- scancel --all
echo

echo "############ 6.2  uninstall the helm releases ############"
helm uninstall slurm -n slurm --wait --timeout 10m
helm uninstall slurm-operator -n slinky --wait --timeout 5m
helm uninstall slurm-operator-crds -n slinky --timeout 5m
echo

echo "############ 6.3  delete the PVCs (releases the EBS volumes) ############"
kubectl -n slurm get pvc
kubectl -n slurm delete pvc --all --timeout=120s
echo

echo "############ 6.4  find the EFS ############"
aws efs describe-file-systems --region $REGION --creation-token ${CLUSTER}-shared \
  --query 'FileSystems[0].{id:FileSystemId,size:SizeInBytes.Value}' --output table
EFS_ID=$(aws efs describe-file-systems --region $REGION --creation-token ${CLUSTER}-shared \
  --query 'FileSystems[0].FileSystemId' --output text)
echo "EFS_ID=$EFS_ID"
echo

echo "############ 6.5  delete the EFS mount targets, then the filesystem ############"
# --keep-efs skips this whole block. The filesystem costs pennies at our size, so
# keeping it is usually the right call if you plan to come back.
# NOTE: the mount targets must still go either way, or eksctl cannot delete the
# VPC -- but without the final delete-file-system the data survives, and 03 will
# find the existing filesystem on the next run.
test "$KEEP_EFS" = "no" || {
  echo "--- --keep-efs: releasing mount targets but KEEPING the filesystem ---"
  echo "    (the VPC cannot be deleted while mount targets exist)"
}
aws efs describe-mount-targets --file-system-id $EFS_ID --region $REGION \
  --query 'MountTargets[].{id:MountTargetId,az:AvailabilityZoneName}' --output table

MT_A=$(aws efs describe-mount-targets --file-system-id $EFS_ID --region $REGION \
  --query 'MountTargets[0].MountTargetId' --output text)
MT_C=$(aws efs describe-mount-targets --file-system-id $EFS_ID --region $REGION \
  --query 'MountTargets[1].MountTargetId' --output text)
echo "MT_A=$MT_A  MT_C=$MT_C"

aws efs delete-mount-target --mount-target-id $MT_A --region $REGION
aws efs delete-mount-target --mount-target-id $MT_C --region $REGION

echo "--- mount targets take ~60s to clear; EFS refuses to delete until they do ---"
sleep 60
aws efs describe-mount-targets --file-system-id $EFS_ID --region $REGION \
  --query 'MountTargets[].MountTargetId' --output text
echo "(must be empty above)"

# THE line that destroys your adapters. Guarded, not commented out.
test "$KEEP_EFS" = "yes" || aws efs delete-file-system --file-system-id $EFS_ID --region $REGION
test "$KEEP_EFS" = "yes" || echo "deleted $EFS_ID"
test "$KEEP_EFS" = "no"  || echo "KEPT filesystem $EFS_ID -- /shared and your adapters survive.
  Step 3 will find and reuse it on the next build. Delete it later with:
  aws efs delete-file-system --file-system-id $EFS_ID --region $REGION"
echo

echo "############ 6.6  delete the cluster (10-15 min) ############"
# The login SG must go BEFORE this. eksctl deletes the VPC, and a VPC with a
# lingering non-default security group in it fails to delete -- with an error that
# does not name the SG. The IRSA role IS in an eksctl CFN stack so it goes
# automatically; the SG and the IAM policy are not, because 03b created them with
# raw aws-cli calls.
echo "--- detach the login SG from the (already deleted) NLB, then remove it ---"
LOGIN_SG=$(aws ec2 describe-security-groups --region $REGION \
  --filters "Name=group-name,Values=${CLUSTER}-login-ssh" \
  --query 'SecurityGroups[0].GroupId' --output text)
echo "LOGIN_SG=$LOGIN_SG"

NODE_SG=$(aws eks describe-cluster --name $CLUSTER --region $REGION \
  --query 'cluster.resourcesVpcConfig.clusterSecurityGroupId' --output text)
echo "NODE_SG=$NODE_SG"

# Drop the node-SG rule that REFERENCES the login SG -- a referenced SG cannot be
# deleted, and the error just says "resource in use".
aws ec2 revoke-security-group-ingress --region $REGION \
  --group-id "$NODE_SG" --protocol tcp --port 22 --source-group "$LOGIN_SG" 2>&1 | tail -1

aws ec2 delete-security-group --region $REGION --group-id "$LOGIN_SG" 2>&1 | tail -1
echo "deleted $LOGIN_SG"
echo

eksctl delete cluster --name $CLUSTER --region $REGION --wait
echo

echo "############ 6.6b  the IAM policy 03b created ############"
# Not in any CFN stack -- eksctl leaves it behind. Free to keep, but it clutters
# IAM and the name collides if you rebuild the lab.
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
aws iam delete-policy \
  --policy-arn arn:aws:iam::${ACCOUNT}:policy/${CLUSTER}-AWSLoadBalancerControllerIAMPolicy 2>&1 | tail -1
echo "deleted the ALB controller IAM policy"
echo

echo "############ 6.7  confirm nothing is left billing ############"
aws ec2 describe-instances --region $REGION \
  --filters "Name=tag:project,Values=slinky-qwen-finetune" \
            "Name=instance-state-name,Values=running,pending" \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType]' --output text
echo "(empty above = clean)"
echo
echo "The ECR repo is kept -- the image is slow to rebuild. Delete it with:"
echo "  aws ecr delete-repository --repository-name dlc-slurmd-qwen --region $REGION --force"
