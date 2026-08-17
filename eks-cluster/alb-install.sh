#!/bin/bash
# AWS Load Balancer Controller + a dedicated security group for the Slurm login
# node's SSH endpoint.
#
# WHY: the login node is fronted by a real internet-facing NLB so the cluster
# behaves like an actual HPC login host -- you ssh in and sbatch. An internet-facing
# SSH port must be locked down, and attaching a custom, auditable security group to
# a LoadBalancer Service requires the AWS Load Balancer Controller (EKS does not
# ship it). This installs the controller and creates that SG, open to your IP only.
#
# Edit REGION / CLUSTER for your setup. Run once, before you install Slinky.
set -euo pipefail
cd "$(dirname "$0")"

REGION=us-west-2
CLUSTER=slinky-qwen
ALB_CHART=3.5.0          # chart version == app version; the IAM policy below is
                         # fetched from the matching v${ALB_CHART} tag so they align

echo "### confirm kubectl is pointed at this cluster ###"
aws eks update-kubeconfig --name "$CLUSTER" --region "$REGION"
kubectl config current-context
echo

echo "### your public IP -- the only address the login SG will allow ###"
MY_IP=$(curl -s https://checkip.amazonaws.com)
echo "MY_IP=$MY_IP"
echo

echo "### cluster VPC + node security group ###"
VPC=$(aws eks describe-cluster --name "$CLUSTER" --region "$REGION" \
  --query 'cluster.resourcesVpcConfig.vpcId' --output text)
NODE_SG=$(aws eks describe-cluster --name "$CLUSTER" --region "$REGION" \
  --query 'cluster.resourcesVpcConfig.clusterSecurityGroupId' --output text)
echo "VPC=$VPC  NODE_SG=$NODE_SG"
echo

echo "### dedicated SG for the login NLB (idempotent) ###"
aws ec2 describe-security-groups --region "$REGION" \
  --filters "Name=vpc-id,Values=${VPC}" "Name=group-name,Values=${CLUSTER}-login-ssh" \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null | grep -q '^sg-' \
  && echo "(login SG already exists, reusing it)" \
  || aws ec2 create-security-group \
    --group-name "${CLUSTER}-login-ssh" \
    --description "SSH to the Slurm login node NLB" \
    --vpc-id "$VPC" --region "$REGION" \
    --query 'GroupId' --output text

LOGIN_SG=$(aws ec2 describe-security-groups --region "$REGION" \
  --filters "Name=vpc-id,Values=${VPC}" "Name=group-name,Values=${CLUSTER}-login-ssh" \
  --query 'SecurityGroups[0].GroupId' --output text)
echo "LOGIN_SG=$LOGIN_SG"
echo

echo "### allow SSH (22) from your IP only ###"
aws ec2 authorize-security-group-ingress --region "$REGION" \
  --group-id "$LOGIN_SG" --protocol tcp --port 22 --cidr "${MY_IP}/32" \
  --query 'SecurityGroupRules[].{rule:SecurityGroupRuleId,cidr:CidrIpv4}' --output table \
  || echo "(rule already present)"
echo

echo "### let the NLB reach the login pod (node SG accepts 22 from the login SG) ###"
# Without this the NLB health check and the SSH connection are dropped by the node
# SG, and the target shows unhealthy with no obvious cause.
aws ec2 authorize-security-group-ingress --region "$REGION" \
  --group-id "$NODE_SG" --protocol tcp --port 22 --source-group "$LOGIN_SG" \
  --query 'SecurityGroupRules[].{rule:SecurityGroupRuleId}' --output table \
  || echo "(rule already present)"
echo

echo "### IAM policy for the controller (fetched from the matching chart tag) ###"
curl -sS -o alb-iam-policy.json \
  "https://raw.githubusercontent.com/kubernetes-sigs/aws-load-balancer-controller/v${ALB_CHART}/docs/install/iam_policy.json"
aws iam create-policy \
  --policy-name "${CLUSTER}-AWSLoadBalancerControllerIAMPolicy" \
  --policy-document file://alb-iam-policy.json \
  --query 'Policy.Arn' --output text \
  || echo "(policy already exists, reusing it)"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
POLICY_ARN="arn:aws:iam::${ACCOUNT}:policy/${CLUSTER}-AWSLoadBalancerControllerIAMPolicy"
echo "POLICY_ARN=$POLICY_ARN"
echo

echo "### IRSA service account (binds the k8s SA to the IAM role, no static keys) ###"
eksctl create iamserviceaccount \
  --cluster "$CLUSTER" --region "$REGION" \
  --namespace kube-system --name aws-load-balancer-controller \
  --role-name "${CLUSTER}-AmazonEKSLoadBalancerControllerRole" \
  --attach-policy-arn "$POLICY_ARN" --approve
echo

echo "### install the controller ###"
helm repo add eks https://aws.github.io/eks-charts --force-update
helm install aws-load-balancer-controller eks/aws-load-balancer-controller \
  --namespace kube-system --version "$ALB_CHART" \
  --set clusterName="$CLUSTER" \
  --set serviceAccount.create=false \
  --set serviceAccount.name=aws-load-balancer-controller \
  --set region="$REGION" --set vpcId="$VPC" \
  --set nodeSelector.role=core \
  --wait --timeout 10m
kubectl -n kube-system get pods -l app.kubernetes.io/name=aws-load-balancer-controller
echo

echo "### done -- put this into slurm-values.yaml.in (or export before installing Slinky): ###"
echo "  LOGIN_SG=$LOGIN_SG"
