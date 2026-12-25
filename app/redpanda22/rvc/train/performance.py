"""CUDA training options. Keep benchmarking workers isolated from the real run."""

import argparse
import copy
import os
import subprocess

import torch


COMPILE_TARGETS = ("off", "decoder", "discriminator", "both")
TUNING_STEPS = 20


def add_performance_arguments(parser):
    parser.add_argument(
        "--torch-compile", choices=COMPILE_TARGETS, default="off",
        help="Compile selected fixed-segment modules with TorchInductor on Linux CUDA.",
    )
    parser.add_argument(
        "--cuda-graphs", action="store_true",
        help="Use torch.compile reduce-overhead mode for eligible CUDA graphs.",
    )
    parser.add_argument(
        "--allow-tf32", action="store_true",
        help="Allow TF32 for FP32 matrix multiplications and convolutions on Ampere or newer GPUs.",
    )
    parser.add_argument(
        "--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True,
        help="Benchmark convolution algorithms on new shapes (enabled by default).",
    )
    parser.add_argument(
        "--pad-to-frames", type=int, default=0,
        help="Round padded training lengths up to this multiple of frames (0 disables).",
    )
    parser.add_argument(
        "--ddp-autotune", action="store_true",
        help="Time isolated DDP trials before training and use the fastest bucket size.",
    )
    parser.add_argument(
        "--nccl-diagnostics", action="store_true",
        help="Print nvidia-smi topology and enable NCCL initialization and transport logs.",
    )


def configure_cuda(args):
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        precision = "tf32" if args.allow_tf32 else "ieee"
        torch.backends.cuda.matmul.fp32_precision = precision
        torch.backends.cudnn.fp32_precision = precision
    else:
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32


def compile_models(
    generator, discriminator, target, cuda_graphs, decoder_cuda_graphs=None
):
    # Compile in place (or per sub-discriminator pair) so pretrained, EMA, and
    # exported state_dict keys stay unchanged and DDP still overlaps backward
    # all-reduces across sub-discriminators.
    dec_graphs = cuda_graphs if decoder_cuda_graphs is None else decoder_cuda_graphs
    if target in ("decoder", "both"):
        generator.dec.compile(mode="reduce-overhead" if dec_graphs else "default")
    if target in ("discriminator", "both"):
        disc_mode = "reduce-overhead" if cuda_graphs else "default"
        if hasattr(discriminator, "compile_submodules"):
            discriminator.compile_submodules(mode=disc_mode)
        else:
            discriminator.compile(mode=disc_mode)


def enable_nccl_diagnostics():
    os.environ.setdefault("NCCL_DEBUG", "INFO")
    os.environ.setdefault("NCCL_DEBUG_SUBSYS", "INIT,GRAPH,P2P,SHM,NET")
    try:
        topology = subprocess.run(
            ["nvidia-smi", "topo", "-m"], capture_output=True, text=True,
            timeout=10, check=True,
        )
        print("Host GPU topology (physical device numbering)\n" + topology.stdout, flush=True)
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Could not query host GPU topology ({error}). Continuing with NCCL logs.")


def report_nccl_peers(device_ids, names):
    """Use CUDA logical IDs, including on hosts with CUDA_VISIBLE_DEVICES set."""
    print(f"NCCL {torch.cuda.nccl.version()} | " + ", ".join(
        f"cuda:{index} {name}" for index, name in zip(device_ids, names)
    ), flush=True)
    for i, left in enumerate(device_ids):
        for right in device_ids[i + 1:]:
            try:
                peer = torch.cuda.can_device_access_peer(left, right) and (
                    torch.cuda.can_device_access_peer(right, left)
                )
            except RuntimeError as error:
                print(f"Peer access query failed for GPUs {left} and {right} ({error}).")
                continue
            status = "available" if peer else "limited, check --nccl-diagnostics for host staging"
            print(f"CUDA peer access {left} <-> {right} | {status}", flush=True)


def tune_bucket_size(args, launch):
    """Measure identical fresh workloads, without touching training state or checkpoints."""
    scores = {}
    for size in dict.fromkeys((args.ddp_bucket_cap_mb, 25, 50, 100, 16)):
        trial = copy.copy(args)
        trial.ddp_bucket_cap_mb = size
        trial.ddp_autotune = False
        trial.nccl_diagnostics = False
        trial.benchmark = True
        trial.cleanup = False
        trial.total_steps = TUNING_STEPS
        print(f"DDP autotune | testing {size} MiB buckets", flush=True)
        scores[size] = launch(trial)
    best = max(scores, key=scores.get)
    print(f"DDP autotune | selected {best} MiB at {scores[best]:.2f} clips/s", flush=True)
    return best
