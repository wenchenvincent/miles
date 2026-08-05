#!/bin/bash
#SBATCH --job-name=dsv4-rl-bf16
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

# ---- fill these in -----------------------------------------------------------
IMAGE=radixark/miles:latest
SHARED=/shared                      # same path on every node (NFS/GPFS/Lustre)
LOCAL=/mnt/nvme                     # node-local NVMe, for Ray spill + optional model copy
IFACE=                              # e.g. ens50f0 — leave empty to let RCCL autodetect

# Pin the run id: --load and --save are both {save-dir}/{run-id}/checkpoints, so a
# fresh id on requeue silently restarts from step 0 instead of resuming.
RUN_ID=${RUN_ID:-dsv4-bf16-4node}

# MODE only changes what a step does (debug_minimal drops over-sampling and the
# dynamic-sampling filter); it does not shorten the run. NUM_ROLLOUT is what bounds
# it -- the script's built-in is 3000 steps, so leave this set for a smoke test and
# unset it (NUM_ROLLOUT= ) for the real run. --extra-args is appended last, so it
# wins over the value the script already passed.
MODE=${MODE:-debug_minimal}
NUM_ROLLOUT=${NUM_ROLLOUT:-2}
# ------------------------------------------------------------------------------

set -euo pipefail

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
HEAD=${NODES[0]}
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname --ip-address | awk '{print $1}')
TAG="miles-$SLURM_JOB_ID"
echo "head=$HEAD ip=$HEAD_IP workers=${NODES[*]:1} tag=$TAG"

# Slurm cannot see inside the docker daemon: containers are children of dockerd,
# not of this job's cgroup. Nothing reaps them on scancel/timeout, so do it here.
cleanup() {
  echo "[cleanup] removing containers"
  for n in "${NODES[@]}"; do
    srun --nodes=1 --ntasks=1 -w "$n" --overlap \
      docker rm -f "$TAG" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT INT TERM

# One long-lived container per node. --network host is required: Ray, RCCL and
# SGLang's router all bind real ports that peers dial across nodes.
launch() {  # launch <node> <command>
  srun --nodes=1 --ntasks=1 -w "$1" --overlap \
    docker run --rm --name "$TAG" \
      --network host --ipc host --shm-size 128g \
      --device /dev/kfd --device /dev/dri --group-add video \
      --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
      -v "$SHARED":"$SHARED" -v "$LOCAL":"$LOCAL" \
      -e MASTER_ADDR="$HEAD_IP" \
      ${WANDB_API_KEY:+-e WANDB_API_KEY=$WANDB_API_KEY} \
      ${IFACE:+-e NCCL_SOCKET_IFNAME=$IFACE -e GLOO_SOCKET_IFNAME=$IFACE} \
      "$IMAGE" bash -lc "$2"
}

# --- Ray workers first: the head submits as soon as the cluster is up ----------
for n in "${NODES[@]:1}"; do
  launch "$n" "
    until ray start --address=$HEAD_IP:6379 --num-gpus=8 \
            --temp-dir=$LOCAL/ray --disable-usage-stats --block; do
      echo 'head not up yet, retrying'; sleep 10
    done
  " &
done

# --- Ray head: starts the cluster, then runs the job in the foreground ---------
launch "$HEAD" "
  ray start --head --node-ip-address=$HEAD_IP --port=6379 \
      --dashboard-host=0.0.0.0 --num-gpus=8 \
      --temp-dir=$LOCAL/ray --disable-usage-stats

  # Block until all 4 nodes register, so training never starts on a short cluster.
  for i in \$(seq 90); do
    n=\$(ray list nodes --format=json 2>/dev/null | grep -c '\"state\": \"ALIVE\"' || true)
    echo \"ray nodes alive: \$n/4\"
    [ \"\$n\" -ge 4 ] && break
    sleep 10
  done
  [ \"\$n\" -ge 4 ] || { echo 'cluster never reached 4 nodes'; exit 1; }

  cd /root/miles
  export MILES_SCRIPT_EXTERNAL_RAY=1
  export RAY_ADDRESS=http://$HEAD_IP:8265

  python scripts/amd/run_deepseek_v4.py train \
      --model-name DeepSeek-V4-Flash-FP8 \
      --num-nodes 4 --num-gpus-per-node 8 \
      --no-fp8-training \
      --run-id $RUN_ID \
      --hf-checkpoint $SHARED/models/DeepSeek-V4-Flash-FP8 \
      --model-dir $SHARED/models \
      --data-dir $SHARED/datasets \
      --save-dir $SHARED/runs \
      --mode $MODE \
      ${NUM_ROLLOUT:+--extra-args \"--num-rollout $NUM_ROLLOUT\"}
" &
HEAD_PID=$!

# Wait on the head only. The workers block forever by design; the trap reaps them.
wait "$HEAD_PID"
RC=$?
echo "[head] exited rc=$RC"
exit $RC
