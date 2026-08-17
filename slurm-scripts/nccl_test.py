"""
8-rank NCCL all_reduce smoke test with a watchdog.

Deliberately uses a LARGE tensor and repeated iterations. A small all_reduce
can PASS on g6/L4 even when real training hangs, because a tiny message never
stresses the intra-node PCIe P2P path where EC2's PCI ACS causes the stall.
That false pass cost real debugging time on the EC2 build, so this test is
sized to actually reproduce the failure.

The watchdog matters: the failure mode is a HANG, not an exception. Without a
timeout this script would sit in futex_wait until Slurm's MaxTime killed it,
telling you nothing. With it, you get a clear "collective did not complete".
"""
import os
import socket
import sys
import threading
import time

import torch
import torch.distributed as dist

TENSOR_MB = int(os.environ.get("TENSOR_MB", "256"))
ITERS = int(os.environ.get("ITERS", "20"))
# Generous enough for a slow-but-working fabric; short enough that a real hang
# is reported in ~2 min rather than at job MaxTime.
WATCHDOG_S = int(os.environ.get("WATCHDOG_S", "120"))


def watchdog(stage: dict) -> None:
    """Hard-exit if a stage stops making progress. A hung NCCL call cannot be
    interrupted from Python, so os._exit is the only reliable way out."""
    while True:
        time.sleep(5)
        if stage.get("done"):
            return
        elapsed = time.time() - stage["t0"]
        if elapsed > WATCHDOG_S:
            print(
                f"\n*** WATCHDOG: stuck in '{stage['name']}' for {elapsed:.0f}s "
                f"on {socket.gethostname()} rank {stage.get('rank')} ***\n"
                "This is the classic g6/L4 symptom: NCCL init completes, then the\n"
                "first large collective never returns. Check NCCL_P2P_DISABLE=1.",
                flush=True,
            )
            os._exit(99)


def main() -> None:
    stage = {"name": "init_process_group", "t0": time.time(), "done": False, "rank": "?"}
    threading.Thread(target=watchdog, args=(stage,), daemon=True).start()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    stage["rank"] = rank

    host = socket.gethostname()
    if rank == 0:
        print(f"world_size={world}  tensor={TENSOR_MB}MB  iters={ITERS}", flush=True)
    print(f"  rank {rank}/{world} local_rank {local_rank} on {host} "
          f"gpu={torch.cuda.get_device_name(local_rank)}", flush=True)
    dist.barrier()

    numel = TENSOR_MB * 1024 * 1024 // 4  # fp32
    x = torch.ones(numel, device=f"cuda:{local_rank}")

    # Warmup, separately timed so we can tell "never started" from "slow".
    stage.update(name="warmup all_reduce", t0=time.time())
    dist.all_reduce(x)
    torch.cuda.synchronize()

    stage.update(name=f"{ITERS}x all_reduce", t0=time.time())
    t0 = time.time()
    for _ in range(ITERS):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dt = time.time() - t0
    stage["done"] = True

    # Correctness on a FRESH tensor. The timing loop above deliberately reuses x
    # across ITERS+1 reductions, so its value is world^(ITERS+1) by now -- for the
    # defaults 8^21 = 9.2e18, which overflows fp32 and is nothing to compare to 8.
    # (An earlier version checked x here and "failed" on every healthy run.) Reduce
    # a clean ones-tensor exactly once and check THAT: each element must equal world.
    check = torch.ones(numel, device=f"cuda:{local_rank}")
    dist.all_reduce(check)
    torch.cuda.synchronize()
    expected = float(world)
    got = check[0].item()
    if abs(got - expected) > 1e-3:
        print(f"  rank {rank} WRONG RESULT: {got} != {expected}", flush=True)
        dist.destroy_process_group()
        sys.exit(1)

    if rank == 0:
        # Bus bandwidth for ring all_reduce: 2*(N-1)/N * size per op.
        total_gb = TENSOR_MB / 1024 * ITERS
        busbw = (total_gb * 2 * (world - 1) / world) / dt
        print(f"\nall_reduce OK: value {got} == world_size {expected}", flush=True)
        print(f"  {ITERS} iters of {TENSOR_MB}MB in {dt:.2f}s", flush=True)
        print(f"  algbw {total_gb/dt:.2f} GB/s   busbw {busbw:.2f} GB/s", flush=True)
        print("\nCheck the log above for 'NET/OFI ... Selected provider is efa'.", flush=True)
        print("If you see 'NET/Socket' instead, EFA did not engage.", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
