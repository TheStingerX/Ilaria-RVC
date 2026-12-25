import os
import sys

os.environ["USE_LIBUV"] = "0" if sys.platform == "win32" else "1"
import argparse
import faulthandler
import glob
import inspect
import json
import logging
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from random import randint
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

now_dir = os.getcwd()
sys.path.append(os.path.join(now_dir))

from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.train.performance import (
    add_performance_arguments,
    compile_models,
    configure_cuda,
    enable_nccl_diagnostics,
    report_nccl_peers,
    tune_bucket_size,
)
from rvc.train.mel_processing import (
    MultiScaleMelSpectrogramLoss,
    mel_spectrogram_torch,
    spec_to_mel_torch,
    spectrogram_torch,
)
from rvc.train.utils import (
    HParams,
    load_checkpoint,
    load_wav_to_torch,
    plot_spectrogram_to_numpy,
    save_checkpoint,
    summarize,
)

from rvc.algorithm import commons
from rvc.train.process.extract_model import extract_model

VOCODERS = ("HiFi-GAN", "RefineGAN")
LR_SCHEDULES = ("exponential", "cosine")
BUCKET_BOUNDARIES = (100, 200, 300, 400, 500, 600, 700, 800, 900)
LATEST_CHECKPOINT_SUFFIX = 2333333
BENCHMARK_WARMUP = 10
DEFAULT_DDP_BUCKET_CAP_MB = 50
DEFAULT_WARMUP_STEPS = 0
DEFAULT_GRAD_CLIP_NORM = 0.0
DEFAULT_WEIGHT_DECAY = 0.01
DISC_JITTER_SHIFT = 64
MSD0_R1_GAMMA = 1.5e-3
MSD0_R1_INTERVAL = 16
UPSAMPLE_EO_WEIGHT = 4.0
NYQUIST_MIRROR_WEIGHT = 40.0
FP16_D_INIT_SCALE = 2048.0
FP16_G_INIT_SCALE = 512.0
FP16_MIN_SCALE = 1.0
FP16_MAX_SCALE = 65536.0

# experimental settings
randomized = True
d_lr_coeff = 1.0
g_lr_coeff = 1.0
d_step_per_g_step = 1
bf16_adamw = False

torch.backends.cudnn.deterministic = False

logging.getLogger("torch").setLevel(logging.ERROR)


class AsyncInferenceExporter:
    def __init__(self, device):
        self.device = device
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="inference-export"
        )
        self.export_future = None
        self.staging_future = None
        self.copy_stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )

    @staticmethod
    def _export_staged(snapshot, copy_event, staging_future, export_args):
        if copy_event is not None:
            try:
                copy_event.synchronize()
            except Exception as error:
                staging_future.set_exception(error)
                raise
            staging_future.set_result(None)
        return extract_model(ckpt=snapshot, **export_args)

    def _stage_cuda(self, state_dict, export_dtype):
        snapshot = {}
        current_stream = torch.cuda.current_stream(self.device)
        try:
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_stream(current_stream)
                for key, value in state_dict.items():
                    if "enc_q" in key:
                        continue
                    value = value.detach()
                    dtype = export_dtype if value.is_floating_point() else value.dtype
                    staged = torch.empty_like(
                        value, device="cpu", dtype=dtype, pin_memory=True
                    )
                    staged.copy_(value, non_blocking=True)
                    snapshot[key] = staged
                copy_event = torch.cuda.Event()
                copy_event.record(self.copy_stream)
        except Exception:
            self.copy_stream.synchronize()
            raise
        return snapshot, copy_event

    @staticmethod
    def _stage_synchronous(state_dict, export_dtype):
        return {
            key: value.detach().to(
                device="cpu",
                dtype=export_dtype if value.is_floating_point() else value.dtype,
                copy=True,
            )
            for key, value in state_dict.items()
            if "enc_q" not in key
        }

    def submit(self, state_dict, export_dtype, **export_args):
        self.wait_for_completion()
        if self.device.type == "cuda":
            snapshot, copy_event = self._stage_cuda(state_dict, export_dtype)
            staging_future = Future()
        else:
            snapshot = self._stage_synchronous(state_dict, export_dtype)
            copy_event = None
            staging_future = Future()
            staging_future.set_result(None)
        self.staging_future = staging_future
        try:
            self.export_future = self.executor.submit(
                self._export_staged,
                snapshot,
                copy_event,
                staging_future,
                dict(export_args, export_dtype=export_dtype),
            )
        except Exception:
            if copy_event is not None:
                copy_event.synchronize()
            self.staging_future = None
            raise

    def wait_for_staging(self):
        if self.staging_future is not None:
            self.staging_future.result()
        self.raise_if_failed()

    def raise_if_failed(self):
        if self.export_future is not None and self.export_future.done():
            self.wait_for_completion()

    def wait_for_completion(self):
        export_future = self.export_future
        if export_future is None:
            return
        try:
            export_future.result()
        finally:
            self.export_future = None
            self.staging_future = None

    def close(self):
        if self.executor is None:
            return
        try:
            self.wait_for_completion()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=False)
            self.executor = None


class GeneratorEMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.updates = 0
        live = {
            key: value
            for key, value in model.state_dict().items()
            if "enc_q" not in key
        }
        self.weights = {key: value.clone() for key, value in live.items()}
        float_keys = [key for key, value in live.items() if value.is_floating_point()]
        self.live_floats = [live[key] for key in float_keys]
        self.ema_floats = [self.weights[key] for key in float_keys]
        self.copied = [
            (self.weights[key], value)
            for key, value in live.items()
            if not value.is_floating_point()
        ]

    @torch.no_grad()
    def update(self):
        self.updates += 1
        beta = self.decay
        decay = beta * (1 - beta ** (self.updates - 1)) / (1 - beta**self.updates)
        torch._foreach_lerp_(self.ema_floats, self.live_floats, 1 - decay)
        for target, value in self.copied:
            target.copy_(value)

    def state_dict(self):
        return {"updates": self.updates, "weights": self.weights}

    @torch.no_grad()
    def load_state_dict(self, state):
        weights = state["weights"]
        if weights.keys() != self.weights.keys():
            raise ValueError("the saved EMA weights do not match the generator")
        for key, value in weights.items():
            self.weights[key].copy_(value)
        self.updates = int(state["updates"])


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description="Train an RVC voice model.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--sample-rate", type=int, required=True)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument(
        "--save-every-steps",
        type=int,
        help="Save the G and D checkpoints every this many steps. The last step always saves them.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Clips per GPU per step.")
    parser.add_argument("--gpus", default="0", help="CUDA device indices joined by -, such as 0-1.")
    parser.add_argument(
        "--ddp-reduce-dtype",
        choices=("auto", "fp32", "bf16", "fp16"),
        default="auto",
        help=(
            "Gradient communication precision. Auto uses BF16 on Ampere+ NCCL GPUs for mixed-precision "
            "training and FP32 otherwise."
        ),
    )
    parser.add_argument(
        "--ddp-bucket-cap-mb",
        type=int,
        default=DEFAULT_DDP_BUCKET_CAP_MB,
        help="DDP gradient bucket size in MB. Larger buckets reduce PCIe launch overhead.",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Micro-batches to accumulate per optimizer step (skips DDP sync on intermediate micro-batches).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help=f"Time a fresh run after {BENCHMARK_WARMUP} warmup steps. Skip resume, logging and checkpoint writes.",
    )
    parser.add_argument("--pretrained-g", default="")
    parser.add_argument("--pretrained-d", default="")
    parser.add_argument(
        "--default-pretrained",
        action="store_true",
        help="Use the project's default pretrained weights for a fresh run.",
    )
    parser.add_argument("--vocoder", choices=VOCODERS, default="HiFi-GAN")
    parser.add_argument("--version", choices=("v1", "v2"), default="v2")
    parser.add_argument(
        "--v3-discriminator",
        action="store_true",
        help="Use 5 period and 3 multi-resolution STFT discriminators alongside the scale branch.",
    )
    parser.add_argument(
        "--full-msd",
        action="store_true",
        help="Replace the compact waveform discriminator with HiFi-GAN's full three-scale MSD.",
    )
    parser.add_argument(
        "--multiscale-mel-loss",
        action="store_true",
        help="Use multi-scale mel spectrogram loss instead of single-scale mel L1 loss.",
    )
    parser.add_argument(
        "--speaker-cond-lr-boost",
        action="store_true",
        help="Apply a decaying LR boost to emb_g and speaker conditioning layers during multi-speaker training.",
    )
    parser.add_argument("--save-only-latest", action="store_true")
    parser.add_argument(
        "--save-every-weights",
        action="store_true",
        help="Save an inference model with every G and D checkpoint. The last step always saves one.",
    )
    parser.add_argument("--cache-data-in-gpu", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="When resuming from G_*.pth and D_*.pth, start the optimizers without their saved moments. The learning rate schedule continues.",
    )
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=DEFAULT_WARMUP_STEPS,
        help="Ramp the learning rate up linearly over this many steps (0 disables warmup).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override the config's starting learning rate (e.g. 2e-4).",
    )
    parser.add_argument(
        "--d-lr-ratio",
        type=float,
        default=None,
        help="Discriminator learning rate multiplier relative to the generator (default: 1.0).",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=DEFAULT_GRAD_CLIP_NORM,
        help="Clip generator and discriminator global gradient norms to this threshold (0 disables clipping).",
    )
    parser.add_argument(
        "--lr-decay-steps",
        type=int,
        default=0,
        help="Apply lr_decay every this many steps instead of once per epoch (0).",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=LR_SCHEDULES,
        default="exponential",
        help="exponential applies lr_decay every epoch or every --lr-decay-steps; cosine decays to --lr-final-ratio at --total-steps.",
    )
    parser.add_argument(
        "--lr-final-ratio",
        type=float,
        default=0.1,
        help="Fraction of the starting learning rate that the cosine schedule reaches at the last step.",
    )
    parser.add_argument(
        "--max-batch-seconds",
        type=float,
        default=0.0,
        help="Limit clips per batch times the longest clip to this much audio (0 disables it).",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="Export inference models from an EMA of the generator weights with this decay (0 disables it).",
    )
    add_performance_arguments(parser)
    args = parser.parse_args(argv)

    if args.cuda_graphs and args.torch_compile == "off":
        parser.error("--cuda-graphs requires --torch-compile decoder, discriminator or both.")
    if not 0 <= args.pad_to_frames <= 900:
        parser.error("--pad-to-frames must be between 0 and 900.")
    if args.benchmark and args.cleanup:
        parser.error("--benchmark cannot be combined with --cleanup.")
    try:
        args.gpu_ids = parse_gpu_ids(args.gpus)
    except ValueError as error:
        parser.error(str(error))
    if args.benchmark and len(args.gpu_ids) > 1 and not torch.cuda.is_available():
        parser.error("A multi-GPU benchmark requires CUDA.")
    if args.save_every_steps is None:
        if not args.benchmark:
            parser.error("--save-every-steps is required for training.")
        args.save_every_steps = args.total_steps
    if args.default_pretrained and (args.pretrained_g or args.pretrained_d):
        parser.error("Choose either --default-pretrained or explicit pretrained paths.")
    for name in (
        "total_steps",
        "save_every_steps",
        "batch_size",
        "ddp_bucket_cap_mb",
        "grad_accum_steps",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1.")
    for name in ("warmup_steps", "lr_decay_steps", "max_batch_seconds", "grad_clip_norm"):
        if not getattr(args, name) >= 0:
            parser.error(f"--{name.replace('_', '-')} cannot be negative.")
    if args.learning_rate is not None and not args.learning_rate > 0:
        parser.error("--learning-rate must be above 0.")
    if args.d_lr_ratio is not None and not args.d_lr_ratio > 0:
        parser.error("--d-lr-ratio must be above 0.")
    if not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be at least 0 and below 1.")
    if not 0 < args.lr_final_ratio <= 1:
        parser.error("--lr-final-ratio must be above 0 and at most 1.")
    if args.version != "v2":
        parser.error("Only RVC v2 training is supported.")
    if args.sample_rate != 22000:
        parser.error("Only 22000 Hz training is supported.")

    args.experiment_dir = os.path.join(now_dir, "logs", args.model_name)
    # Defer CUDA device property queries into worker processes so the parent
    # never initializes an idle CUDA context on GPU 0 before mp.spawn.
    args.configured_precision = configured_precision()
    args.train_dtype = torch.float32
    args.export_dtype = torch.float32
    args.reduce_dtype = torch.float32
    if args.sample_rate == 22000:
        args.full_msd = True
        args.multiscale_mel_loss = True
        args.v3_discriminator = True
    args.disc_version = "v3" if args.v3_discriminator else args.version
    return args


def available_cpu_count():
    """Return usable CPU cores, respecting Linux affinity masks and Docker cgroup quotas."""
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = len(os.sched_getaffinity(0))
            if affinity > 0:
                limits.append(affinity)
        except OSError:
            pass
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8") as f:
            parts = f.read().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    limits.append(max(1, math.ceil(quota / period)))
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r", encoding="utf-8") as f:
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r", encoding="utf-8") as f:
            period = int(f.read().strip())
        if quota > 0 and period > 0:
            limits.append(max(1, math.ceil(quota / period)))
    except (OSError, ValueError):
        pass
    return max(1, min(limits))


def parse_gpu_ids(gpus):
    parts = [item.strip() for item in str(gpus).split("-")]
    if not parts or any(not part for part in parts):
        raise ValueError("--gpus must list non-negative CUDA device indices separated by -.")
    try:
        device_ids = [int(part) for part in parts]
    except ValueError as error:
        raise ValueError(
            "--gpus must list non-negative CUDA device indices separated by -."
        ) from error
    if len(set(device_ids)) != len(device_ids) or any(index < 0 for index in device_ids):
        raise ValueError("--gpus must list distinct, non-negative CUDA device indices.")
    return device_ids


def configured_precision():
    try:
        with open(
            os.path.join(now_dir, "assets", "config.json"), "r", encoding="utf-8"
        ) as f:
            return json.load(f)["precision"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return "fp32"


def resolve_train_dtype(precision, cuda_available, bf16_supported, device_names=()):
    if precision == "bf16" and cuda_available and bf16_supported:
        train_dtype = torch.bfloat16
    elif precision == "fp16" and cuda_available:
        train_dtype = torch.float16
    else:
        train_dtype = torch.float32
    export_dtype = torch.float32 if train_dtype == torch.float32 else torch.float16
    unreliable = []
    if train_dtype == torch.float16:
        unreliable = [
            name for name in device_names if "GTX16" in name.upper().replace(" ", "")
        ]
        if unreliable:
            train_dtype = torch.float32
    return train_dtype, export_dtype, unreliable


def configured_train_dtype():
    precision = configured_precision()
    cuda_available = torch.cuda.is_available()
    bf16_supported = cuda_available and torch.cuda.is_bf16_supported()
    train_dtype, _, _ = resolve_train_dtype(precision, cuda_available, bf16_supported)
    return train_dtype


def fp16_unreliable_gpus(gpus):
    names = [torch.cuda.get_device_name(index) for index in parse_gpu_ids(gpus)]
    return [name for name in names if "GTX16" in name.upper().replace(" ", "")]


def load_experiment_config(args):
    config_save_path = os.path.join(args.experiment_dir, "config.json")
    try:
        with open(config_save_path, "r", encoding="utf-8") as f:
            config = HParams(**json.load(f))
    except FileNotFoundError:
        print(
            f"Config file not found at {config_save_path}. Did you run preprocessing and feature extraction steps?"
        )
        sys.exit(1)

    config.data.training_files = os.path.join(args.experiment_dir, "filelist.txt")
    expected_feature_dim = 256 if args.version == "v1" else 768
    configured_feature_dim = int(getattr(config.model, "text_enc_hidden_dim", 768))
    if configured_feature_dim != expected_feature_dim:
        raise ValueError(
            f"RVC {args.version} training requires {expected_feature_dim}-channel features, "
            f"but the experiment config uses {configured_feature_dim}."
        )
    return config


def read_model_info(args):
    try:
        with open(
            os.path.join(args.experiment_dir, "model_info.json"), "r", encoding="utf-8"
        ) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def check_dataset_sample_rate(args, config):
    dataset_format = str(read_model_info(args).get("dataset_format", "wav")).lower()
    if dataset_format not in {"wav", "flac"}:
        dataset_format = "wav"
    wavs = glob.glob(
        os.path.join(args.experiment_dir, "sliced_audios", f"*.{dataset_format}")
    )
    if not wavs:
        print(f"No {dataset_format} file found.")
        return
    _, sr = load_wav_to_torch(wavs[0])
    if sr != config.data.sample_rate:
        print(
            f"Error: Pretrained model sample rate ({config.data.sample_rate} Hz) does not match dataset audio sample rate ({sr} Hz)."
        )
        sys.exit(1)


def remove_previous_attempt(experiment_dir):
    for root, dirs, files in os.walk(experiment_dir, topdown=False):
        for name in files:
            file_name, file_extension = os.path.splitext(name)
            if (
                file_extension in (".0", ".pth")
                or name.endswith((".spec.pt", ".pth.tmp"))
                or (file_name.startswith("added") and file_extension == ".index")
            ):
                os.remove(os.path.join(root, name))
        for name in dirs:
            if name == "eval":
                folder_path = os.path.join(root, name)
                for item in os.listdir(folder_path):
                    item_path = os.path.join(folder_path, item)
                    if os.path.isfile(item_path):
                        os.remove(item_path)
                os.rmdir(folder_path)


def cpu_allreduce_hook(group, bucket):
    buffer = bucket.buffer()
    work = dist.all_reduce(buffer.cpu(), group=group, async_op=True)
    world_size = dist.get_world_size(group)

    def unstage(future):
        return buffer.copy_(future.value()[0].div_(world_size))

    return work.get_future().then(unstage)


def make_compress_hook(dtype):
    """Compress DDP gradient buckets to BF16/FP16 after dividing in FP32 to prevent overflow."""

    def hook(group, bucket):
        group_to_use = group if group is not None else dist.group.WORLD
        world_size = dist.get_world_size(group_to_use)
        buffer = bucket.buffer()
        buffer.div_(world_size)
        compressed = buffer.to(dtype)
        work = dist.all_reduce(compressed, group=group_to_use, async_op=True)

        def decompress(future):
            return buffer.copy_(future.value()[0])

        return work.get_future().then(decompress)

    return hook


def ddp_reduce_dtype(args, device_ids, capabilities=None):
    # Decide identically on every rank so all ranks execute matching collectives,
    # even when the selected GPUs have different compute capabilities.
    if len(device_ids) == 1 or args.ddp_reduce_dtype == "fp32":
        return torch.float32
    if args.ddp_reduce_dtype == "auto" and args.train_dtype == torch.float32:
        return torch.float32
    nccl_ready = sys.platform != "win32" and dist.is_nccl_available()
    if args.ddp_reduce_dtype == "fp16":
        if nccl_ready:
            return torch.float16
        raise ValueError("FP16 gradient communication requires Linux CUDA with NCCL.")
    bf16_capable = False
    if nccl_ready and torch.cuda.nccl.version() >= (2, 10):
        if capabilities is None:
            capabilities = [torch.cuda.get_device_capability(i) for i in device_ids]
        bf16_capable = all(cap[0] >= 8 for cap in capabilities)
    if args.ddp_reduce_dtype == "bf16":
        if bf16_capable:
            return torch.bfloat16
        raise ValueError(
            "BF16 gradient communication requires NCCL 2.10+ and BF16-capable GPUs."
        )
    if bf16_capable:
        return torch.bfloat16
    return torch.float32


SPEAKER_COND_BOOST_MAX = 10.0
SPEAKER_COND_BOOST_STEPS = 10000
SPEAKER_EMB_BOOST_MIN = 3.0


def speaker_cond_lr_multiplier(step, role):
    """Cosine-decay LR boost for multi-speaker emb_g and conditioning projections."""
    if role not in ("cond", "emb"):
        return 1.0
    floor = SPEAKER_EMB_BOOST_MIN if role == "emb" else 1.0
    progress = min(1.0, max(0, int(step)) / SPEAKER_COND_BOOST_STEPS)
    return floor + (SPEAKER_COND_BOOST_MAX - floor) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


def build_optimizer_param_groups(
    model, weight_decay=DEFAULT_WEIGHT_DECAY, split_speaker_cond=False
):
    """Keep the old checkpoint layout, optionally splitting multi-speaker emb_g and cond layers."""
    embedding_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
    }
    kernels, other, cond_params, emb_params = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if split_speaker_cond and name == "emb_g.weight":
            emb_params.append(param)
            continue
        if split_speaker_cond and (
            name.startswith("dec.cond.") or ".cond_layer." in name
        ):
            cond_params.append(param)
            continue
        if (
            id(param) in embedding_ids
            or param.ndim <= 1
            or name.endswith(
                (
                    ".bias",
                    ".original1",
                    ".weight_v",
                )
            )
        ):
            other.append(param)
        else:
            kernels.append(param)
    groups = [
        {"params": params, "weight_decay": weight_decay}
        for params in (kernels, other)
        if params
    ]
    if cond_params:
        groups.append(
            {"params": cond_params, "weight_decay": weight_decay, "lr_role": "cond"}
        )
    if emb_params:
        groups.append({"params": emb_params, "weight_decay": 0.0, "lr_role": "emb"})
    return groups


def jitter_discriminator_pair(
    wave, y_hat, max_shift=DISC_JITTER_SHIFT, generator=None
):
    """Crop (wave, y_hat) at a shared random offset in [0, max_shift) with static length T - max_shift."""
    length = min(wave.size(-1), y_hat.size(-1))
    if max_shift <= 0 or length <= max_shift * 2:
        return wave, y_hat
    offset = int(torch.randint(0, max_shift, (), generator=generator).item())
    out_len = length - max_shift
    return (
        wave[..., offset : offset + out_len].contiguous(),
        y_hat[..., offset : offset + out_len].contiguous(),
    )


def msd0_r1_penalty(disc, real_audio):
    """Compute length- and batch-invariant R1 gradient penalty on all MSD scale branches."""
    subs = getattr(disc, "discriminators", None)
    if not subs:
        return None
    scale_subs = [s for s in subs if s.__class__.__name__ == "DiscriminatorS"]
    if not scale_subs:
        return None
    scale_pool = getattr(disc, "scale_pool", None)
    with torch.amp.autocast(device_type=real_audio.device.type, enabled=False):
        x_scale = real_audio.detach().float()
        penalties = []
        for idx, sub in enumerate(scale_subs):
            if idx > 0 and scale_pool is not None:
                x_scale = scale_pool(x_scale)
            x_branch = x_scale.detach().requires_grad_(True)
            score, _ = sub(x_branch)
            grad_x = torch.autograd.grad(
                outputs=score.float().sum(),
                inputs=x_branch,
                create_graph=True,
                only_inputs=True,
            )[0]
            penalties.append(grad_x.pow(2).mean())
        return sum(penalties)


def upsample_anti_imaging_loss(generator):
    """Penalize even/odd tap imbalance on all stride-2 even-kernel ConvTranspose1d upsamplers."""
    dec = getattr(generator, "dec", None)
    ups = getattr(dec, "ups", None)
    if not ups:
        return None
    losses = []
    for up in ups:
        if getattr(up, "stride", None) != (2,):
            continue
        weight = up.weight.float()
        if weight.ndim != 3 or weight.size(-1) % 2 != 0:
            continue
        diff = weight[..., 0::2].sum(dim=-1) - weight[..., 1::2].sum(dim=-1)
        losses.append(diff.pow(2).sum() / (weight.pow(2).sum() + 1e-12))
    if not losses:
        return None
    return sum(losses)


_NYQUIST_MIRROR_WINDOWS = {}


def _nyquist_mirror_axes(
    y, n_fft=512, hop_length=128, *, detach_lo_and_denom=False, eps=1e-5
):
    """Per-clip, per-bin squared mirror coherence for both Fs/2 (ups.3) and Fs/4 (ups.2) axes.

    Evaluated per clip over time (dim=2) and per STFT bin using a single ``center=False`` STFT
    with ``hop_length`` divisible by 4 so both (-1)^n (Fs/2) and cos(pi*n/2) (Fs/4) imaging
    keep constant phase across frames. When ``detach_lo_and_denom=True``, gradients flow only
    into the imaged mirror/sideband bins and cannot inflate the denominator with added noise.
    """
    with torch.amp.autocast(device_type=y.device.type, enabled=False):
        wav = y.float()
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        elif wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.size(-1) < n_fft:
            return None
        key = (n_fft, wav.device)
        window = _NYQUIST_MIRROR_WINDOWS.get(key)
        if window is None:
            window = torch.hann_window(n_fft, device=wav.device, dtype=torch.float32)
            _NYQUIST_MIRROR_WINDOWS[key] = window
        spec = torch.stft(
            wav,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window,
            center=False,
            return_complex=True,
        )
        half = n_fft // 4
        quarter = n_fft // 8
        if quarter <= 4:
            return None

        def pair_coh(lo, hi, *, conj_lo=False):
            lo_use = lo.detach() if detach_lo_and_denom else lo
            prod = (lo_use.conj() * hi) if conj_lo else (lo_use * hi)
            cross = prod.mean(dim=2)
            cross_sq = cross.real.pow(2) + cross.imag.pow(2)
            lo_pow = (lo_use.real.pow(2) + lo_use.imag.pow(2)).mean(dim=2)
            hi_for_pow = hi.detach() if detach_lo_and_denom else hi
            hi_pow = (hi_for_pow.real.pow(2) + hi_for_pow.imag.pow(2)).mean(dim=2)
            coh2 = cross_sq / ((lo_pow + eps) * (hi_pow + eps * lo_pow + eps))
            # Blend 75% per-clip low-band power weighting (focusing on active F0 and harmonics)
            # with 25% uniform weighting across the full mirror band.
            lo_pow_d = lo_pow.detach()
            w_lo = lo_pow_d / (lo_pow_d.sum(dim=1, keepdim=True) + eps)
            weights = 0.75 * w_lo + (0.25 / coh2.size(1))
            return coh2, weights

        # Axis 1: Fs/2 - f (final stride-2 upsampler, k + (N/2 - k) = N/2).
        ax_u3 = pair_coh(
            spec[:, 2 : half - 2, :],
            torch.flip(spec[:, half + 3 : n_fft // 2 - 1, :], dims=[1]),
            conj_lo=False,
        )
        # Axes 2 & 3: Fs/4 - f and Fs/4 + f (penultimate stride-2 upsampler, carrier at N/4).
        lo2 = spec[:, 2 : quarter - 2, :]
        ax_u2_lo = pair_coh(
            lo2,
            torch.flip(spec[:, quarter + 3 : half - 1, :], dims=[1]),
            conj_lo=False,
        )
        ax_u2_hi = pair_coh(
            lo2,
            spec[:, half + 2 : half + quarter - 2, :],
            conj_lo=True,
        )
        return ax_u3, ax_u2_lo, ax_u2_hi


def nyquist_mirror_energy(y, n_fft=512, hop_length=128):
    """Mean per-clip weighted squared mirror coherence across Fs/2 and Fs/4 axes."""
    axes = _nyquist_mirror_axes(y, n_fft=n_fft, hop_length=hop_length)
    if axes is None:
        return y.new_zeros((), dtype=torch.float32)
    m_u3, m_u2_lo, m_u2_hi = [(c * w).sum(dim=1).mean() for c, w in axes]
    return 0.5 * m_u3 + 0.25 * (m_u2_lo + m_u2_hi)


def nyquist_mirror_loss(y_hat, wave, *, return_raw=False):
    """Penalize per-clip Fs/2 and Fs/4 mirror coherence in y_hat above the real batch's floor."""
    length = min(y_hat.size(-1), wave.size(-1))
    if length < 512:
        zero = y_hat.new_zeros((), dtype=torch.float32)
        return (zero, zero) if return_raw else zero
    y_hat = y_hat[..., :length]
    wave = wave[..., :length]
    with torch.no_grad():
        real_axes = _nyquist_mirror_axes(wave.detach())
        if real_axes is None:
            zero = y_hat.new_zeros((), dtype=torch.float32)
            return (zero, zero) if return_raw else zero
        floors = [
            torch.maximum(rc, (rc * rw).sum(dim=1).mean() * 2.0)
            for rc, rw in real_axes
        ]
    fake_axes = _nyquist_mirror_axes(y_hat, detach_lo_and_denom=True)
    ex_u3, ex_u2_lo, ex_u2_hi = [
        (torch.nn.functional.relu(fc - fl) * fw).sum(dim=1).mean()
        for (fc, fw), fl in zip(fake_axes, floors)
    ]
    excess = ex_u3 + 0.5 * (ex_u2_lo + ex_u2_hi)
    r_u3, r_u2_lo, r_u2_hi = [(fc.detach() * fw).sum(dim=1).mean() for fc, fw in fake_axes]
    raw = 0.5 * r_u3 + 0.25 * (r_u2_lo + r_u2_hi)
    return (excess, raw) if return_raw else excess


class DiscriminatorInfo(NamedTuple):
    version: str
    full_msd: bool


def discriminator_checkpoint_info(checkpoint_path):
    """Identify the scale layout and period/STFT branches from tensor metadata."""
    if not checkpoint_path or checkpoint_path == "None":
        return None
    try:
        ckpt = torch.load(checkpoint_path, map_location="meta", weights_only=True)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else None
    except Exception:
        return None
    if not isinstance(state, dict):
        return None

    # Only the full MSD has a seventh convolution in the first scale.
    full_msd = any(key.startswith("discriminators.0.convs.6.") for key in state)
    indices = {
        key.split(".")[1]
        for key in state
        if key.startswith("discriminators.")
    }
    num_scales = 3 if full_msd else 1
    if len(indices) == num_scales + 6:
        version = "v1"
    elif len(indices) == num_scales + 8:
        # V3 has five period branches followed by STFT kernels of width nine.
        prefix = f"discriminators.{num_scales + 5}.convs.0."
        has_stft = any(
            key.startswith(prefix) and value.ndim == 4 and value.shape[-1] == 9
            for key, value in state.items()
        )
        version = "v3" if has_stft else "v2"
    else:
        return None
    return DiscriminatorInfo(version, full_msd)


def resolve_discriminator_checkpoint(args, last_d, rank):
    """Skip incompatible default D weights and require a match for custom or resumed D."""
    source = last_d or args.pretrained_d
    info = discriminator_checkpoint_info(source)
    if info is None:
        return None
    if info.version == args.disc_version and info.full_msd == args.full_msd:
        return info

    saved = "full HiFi-GAN MSD" if info.full_msd else "compact scale discriminator"
    selected = "full HiFi-GAN MSD" if args.full_msd else "compact scale discriminator"
    message = (
        f"{os.path.basename(source)} uses {info.version} with {saved}, "
        f"but training is configured for {args.disc_version} with {selected}."
    )
    if last_d or not args.default_pretrained:
        raise ValueError(
            f"{message} Match the checkpoint's discriminator settings or start "
            "a new experiment with compatible weights."
        )
    if rank == 0:
        print(f"{message} Skipping default discriminator weights and training D from scratch.")
    args.pretrained_d = ""
    return None


def wrap_ddp(
    model,
    device,
    reduce_dtype,
    bucket_cap_mb=DEFAULT_DDP_BUCKET_CAP_MB,
    static_graph=False,
):
    options = {
        "gradient_as_bucket_view": True,
        "bucket_cap_mb": bucket_cap_mb,
    }
    if static_graph:
        options["static_graph"] = True
    # Cloud images can ship older PyTorch builds than requirements.txt.
    if "batched_grad_copy" in inspect.signature(DDP).parameters:
        options["batched_grad_copy"] = True
    if device.type == "cuda":
        options["device_ids"] = [device.index]
    model = DDP(model, **options)
    if device.type == "cuda" and dist.get_backend() == "gloo":
        model.register_comm_hook(None, cpu_allreduce_hook)
    elif reduce_dtype in (torch.bfloat16, torch.float16):
        model.register_comm_hook(None, make_compress_hook(reduce_dtype))
    return model


def latest_checkpoint_pair(experiment_dir):
    generators = sorted(
        glob.glob(os.path.join(experiment_dir, "G_*.pth")),
        key=os.path.getmtime,
        reverse=True,
    )
    for generator in generators:
        discriminator = os.path.join(
            experiment_dir, "D_" + os.path.basename(generator)[2:]
        )
        if os.path.isfile(discriminator):
            return generator, discriminator
    if generators:
        return generators[0], None
    discriminators = glob.glob(os.path.join(experiment_dir, "D_*.pth"))
    return None, discriminators[0] if discriminators else None


def main():
    args = parse_arguments()
    config = load_experiment_config(args)
    check_dataset_sample_rate(args, config)

    if torch.cuda.is_available():
        device_type = "cuda"
        device_ids = list(args.gpu_ids)
        device_count = torch.cuda.device_count()
        if any(index >= device_count for index in device_ids):
            raise ValueError("--gpus must list distinct, available CUDA devices.")
    elif torch.backends.mps.is_available():
        device_type = "mps"
        device_ids = [0]
    else:
        device_type = "cpu"
        device_ids = [0]

    linux_cuda = sys.platform.startswith("linux") and device_type == "cuda"
    if args.torch_compile != "off" and not linux_cuda:
        raise ValueError("Selective torch.compile requires Linux CUDA training.")
    world_size = len(device_ids)
    if args.ddp_autotune or args.nccl_diagnostics:
        if not (linux_cuda and world_size > 1 and dist.is_nccl_available()):
            raise ValueError("DDP autotuning and NCCL diagnostics require multiple Linux CUDA GPUs with NCCL.")
    if args.nccl_diagnostics:
        enable_nccl_diagnostics()

    if args.default_pretrained and (
        args.benchmark or args.cleanup or not any(latest_checkpoint_pair(args.experiment_dir))
    ):
        from shared.tools.pretrained_selector import pretrained_selector

        args.pretrained_g, args.pretrained_d = pretrained_selector(
            args.vocoder, args.sample_rate, args.version
        )

    if world_size > 1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        # Avoid multi-process OpenMP/BLAS thread oversubscription under mp.spawn.
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(var, "1")
    if args.ddp_autotune:
        args.ddp_bucket_cap_mb = tune_bucket_size(
            args, lambda trial: launch_workers(trial, config, device_type, device_ids)
        )
    if args.cleanup:
        remove_previous_attempt(args.experiment_dir)
    launch_workers(args, config, device_type, device_ids)


def launch_workers(args, config, device_type, device_ids):
    world_size = len(device_ids)
    if world_size == 1:
        run(0, 1, args, config, device_type, device_ids)
        return
    os.environ["MASTER_PORT"] = str(randint(20000, 55555))
    # Only rank zero writes the score, and the parent reads it after join.
    score = mp.get_context("spawn").RawValue("d", 0) if args.benchmark else None
    mp.spawn(
        run,
        args=(world_size, args, config, device_type, device_ids, score),
        nprocs=world_size,
        join=True,
    )
    if score is not None:
        if score.value <= 0:
            raise RuntimeError("DDP benchmark returned no throughput measurement.")
        return score.value


def resolve_worker_precision(rank, world_size, args, device_type, device_ids):
    if device_type != "cuda":
        args.train_dtype = torch.float32
        args.export_dtype = torch.float32
        args.reduce_dtype = torch.float32
        return
    device_id = device_ids[rank]
    local_info = (
        torch.cuda.get_device_name(device_id),
        torch.cuda.get_device_capability(device_id),
        bool(torch.cuda.is_bf16_supported()),
    )
    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_info)
    else:
        gathered = [local_info]
    names = [info[0] for info in gathered]
    if (
        rank == 0
        and world_size > 1
        and dist.get_backend() == "nccl"
        and getattr(args, "nccl_diagnostics", False)
    ):
        report_nccl_peers(device_ids, names)
    capabilities = [info[1] for info in gathered]
    bf16_supported = all(info[2] for info in gathered)
    args.train_dtype, args.export_dtype, unreliable = resolve_train_dtype(
        args.configured_precision,
        cuda_available=True,
        bf16_supported=bf16_supported,
        device_names=names,
    )
    if unreliable and rank == 0:
        print(
            f"FP16 training is unreliable on {', '.join(unreliable)}, so this run trains in FP32."
        )
    args.reduce_dtype = ddp_reduce_dtype(args, device_ids, capabilities=capabilities)


def run(rank, world_size, args, config, device_type, device_ids, score=None):
    faulthandler.enable()
    if world_size > 1:
        threads = 1 if device_type == "cuda" else max(1, available_cpu_count() // world_size)
        torch.set_num_threads(threads)
    device_id = device_ids[rank]
    if device_type == "cuda":
        torch.cuda.set_device(device_id)
        device = torch.device("cuda", device_id)
        configure_cuda(args)
        # Probe ZLUDA only on the assigned GPU, never in DataLoader workers.
        import shared.zluda
    else:
        device = torch.device(device_type)
    if world_size > 1:
        backend = "gloo" if sys.platform == "win32" or device_type != "cuda" else "nccl"
        pg_kwargs = {}
        if (
            backend == "nccl"
            and device_type == "cuda"
            and "device_id" in inspect.signature(dist.init_process_group).parameters
        ):
            pg_kwargs["device_id"] = device
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            world_size=world_size,
            rank=rank,
            **pg_kwargs,
        )
    try:
        resolve_worker_precision(rank, world_size, args, device_type, device_ids)
        torch.manual_seed(config.train.seed + rank)
        rate = Trainer(rank, world_size, args, config, device).fit()
        if rank == 0 and score is not None:
            score.value = rate
    finally:
        if world_size > 1:
            dist.destroy_process_group()


class Trainer:
    def __init__(self, rank, world_size, args, config, device):
        self.rank = rank
        self.world_size = world_size
        self.args = args
        self.config = config
        self.device = device
        self.segment_frames = config.train.segment_size // config.data.hop_length
        self.log_interval = int(config.train.log_interval)
        if self.log_interval < 1:
            raise ValueError("train.log_interval must be at least 1")
        self.use_amp = device.type == "cuda" and args.train_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        self.cache_in_gpu = device.type == "cuda" and getattr(args, "cache_data_in_gpu", False)
        self.grad_accum_steps = max(1, int(getattr(args, "grad_accum_steps", 1)))
        self.cuda_graphs = getattr(args, "cuda_graphs", False)
        self.decoder_cuda_graphs = (
            self.cuda_graphs
            and self.grad_accum_steps == 1
            and getattr(args, "torch_compile", "off") in ("decoder", "both")
        )
        self.workers = max(1, min(4, available_cpu_count() // world_size))
        self.defer_spec = False
        self.input_stream = None
        self.pending_rng = None
        self._micro_batches = []
        self.global_step = 0
        self.loss_sums = torch.zeros(6, device=device, dtype=torch.float32)
        self.batch_count = torch.zeros(1, device=device, dtype=torch.float32)
        self.cache = None
        self.dataset = None
        self.loader = None
        self.last_batch = None
        self.writer = None
        self.exporter = None
        self.ema = None
        self.lr_schedule = None
        self.progress = None
        self.epoch = 0
        self.epoch_step = 0
        self.logged_losses = None
        self._skipped_steps = {"D": 0, "G": 0}
        self._disc_jitter_rng = torch.Generator(device="cpu")
        self._disc_jitter_rng.manual_seed(int(config.train.seed) + int(rank))
        self._last_msd0_r1 = None
        self._last_nyquist_mirror = None

    def _apply_lr_overrides(self):
        if self.args.learning_rate is not None:
            new_g_initial = self.args.learning_rate * g_lr_coeff
            for group in self.optim_g.param_groups:
                old_initial = group["initial_lr"]
                scale = new_g_initial / old_initial if old_initial > 0 else 1.0
                group["initial_lr"] = new_g_initial
                group["lr"] = group["lr"] * scale
            if self.args.d_lr_ratio is None:
                default_d_ratio = float(
                    getattr(self.config.train, "d_lr_ratio", d_lr_coeff)
                )
                new_d_initial = self.args.learning_rate * default_d_ratio
                for group in self.optim_d.param_groups:
                    old_initial = group["initial_lr"]
                    scale = new_d_initial / old_initial if old_initial > 0 else 1.0
                    group["initial_lr"] = new_d_initial
                    group["lr"] = group["lr"] * scale
        if self.args.d_lr_ratio is not None:
            g_initial = self.optim_g.param_groups[0]["initial_lr"]
            new_d_initial = g_initial * self.args.d_lr_ratio
            for group in self.optim_d.param_groups:
                old_initial = group["initial_lr"]
                scale = new_d_initial / old_initial if old_initial > 0 else 1.0
                group["initial_lr"] = new_d_initial
                group["lr"] = group["lr"] * scale

    def fit(self):
        self.build_data()
        last_g, last_d = None, None
        if not self.args.benchmark:
            last_g, last_d = latest_checkpoint_pair(self.args.experiment_dir)
        self.build_models(last_g, last_d)
        epoch, start_batch, extra = self.restore(last_g, last_d)
        for optimizer in (self.optim_g, self.optim_d):
            for group in optimizer.param_groups:
                group.setdefault("initial_lr", group["lr"])
        if last_g and (
            self.args.learning_rate is not None or self.args.d_lr_ratio is not None
        ):
            self._apply_lr_overrides()
        if self.args.lr_schedule == "cosine":
            self.build_lr_schedule(extra.get("lr_schedule"))
        if self.rank == 0 and self.args.ema_decay > 0:
            self.build_ema(last_g, extra.get("ema"))

        if self.args.benchmark:
            return self.benchmark()

        if self.rank == 0:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(
                log_dir=os.path.join(self.args.experiment_dir, "eval"),
                purge_step=self.global_step + 1 if self.global_step else 0,
                max_queue=1000,
            )
            self.exporter = AsyncInferenceExporter(self.device)

        if self.rank == 0:
            print(self.summary(epoch, start_batch, last_g))
            max_dup = getattr(self.sampler, "max_bucket_duplication", 1.0)
            if max_dup > 2.0:
                print(
                    f"Warning: at least one length bucket has fewer clips than the global "
                    f"batch size (up to {max_dup:.1f}x clip duplication per batch). "
                    f"Consider lowering --batch-size or using a larger dataset."
                )
        total_steps = self.args.total_steps
        finished = self.global_step >= total_steps
        if finished and self.rank == 0:
            print(
                f"{self.args.model_name} already reached step {total_steps}. "
                "Raise the total steps to continue training."
            )
        self.progress = tqdm(
            total=max(total_steps, self.global_step),
            initial=self.global_step,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
            disable=self.rank != 0 or finished,
        )
        try:
            while self.global_step < total_steps:
                self.train_epoch(epoch, start_batch)
                epoch, start_batch = epoch + 1, 0
        finally:
            self.progress.close()
            if self.exporter is not None:
                self.exporter.close()
            if self.writer is not None:
                self.writer.close()
        if self.rank == 0 and not finished:
            if self.device.type == "cuda":
                print(f"Peak CUDA allocation: {torch.cuda.max_memory_allocated(self.device)/1048576:.1f} MiB")
            print(
                f"{self.args.model_name} | training completed at epoch {self.epoch}, step {self.global_step}"
            )

    def benchmark(self):
        """Measure completed training work, including input loading, across all ranks."""

        def timestamp():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if self.world_size > 1:
                dist.barrier()
            return time.perf_counter()

        warmup = BENCHMARK_WARMUP
        steps = self.args.total_steps
        if self.rank == 0:
            print(self.summary(1, 0, None), flush=True)
        clips = 0
        epoch = 1
        micro = 0
        start = None
        while True:
            self.sampler.set_epoch(epoch)
            for index, (batch, frame_count_cpu) in enumerate(self.batches()):
                if micro == 0:
                    self.set_learning_rate(epoch)
                    micro_target = min(self.grad_accum_steps, len(self.sampler) - index)
                if self.grad_accum_steps == 1:
                    self.train_step(batch, frame_count_cpu=frame_count_cpu)
                    stepped = True
                else:
                    stepped = self.train_micro_step(
                        batch,
                        micro,
                        micro_target,
                        frame_count_cpu=frame_count_cpu,
                    )
                    micro = 0 if stepped else micro + 1
                if start is not None:
                    clips += batch[0].size(0) * self.world_size
                if stepped and self.global_step == warmup:
                    start = timestamp()
                if stepped and self.global_step == warmup + steps:
                    elapsed = timestamp() - start
                    if self.rank == 0:
                        print(
                            f"Benchmark | {clips} clips in {elapsed:.2f} s | "
                            f"{clips / elapsed:.2f} clips/s | {steps / elapsed:.2f} steps/s"
                        )
                    return clips / elapsed
            epoch += 1

    def summary(self, epoch, start_batch, last_g):
        args, data = self.args, self.config.data
        precision = (
            {torch.float16: "FP16", torch.bfloat16: "BF16"}[args.train_dtype]
            if self.use_amp
            else "FP32"
        )
        device = f"GPU {args.gpus}" if self.device.type == "cuda" else self.device.type.upper()
        rows = self.config.model.spk_embed_dim
        speakers = len(self.dataset.speaker_ids) if self.dataset is not None else rows
        speaker_summary = f"{speakers} speaker{'' if speakers == 1 else 's'}"
        if speakers != rows:
            speaker_summary += f" ({rows} embedding rows)"
        steps_per_epoch = math.ceil(len(self.sampler) / self.grad_accum_steps)
        parts = [
            args.model_name,
            f"{args.vocoder} {data.sample_rate} Hz {args.version}",
            speaker_summary,
            f"{device} {precision}",
            f"batch {args.batch_size} per device, {steps_per_epoch} steps per epoch",
        ]
        if self.world_size > 1:
            reduction = {
                torch.bfloat16: "BF16",
                torch.float16: "FP16",
            }.get(args.reduce_dtype, "FP32")
            parts.append(
                f"DDP {dist.get_backend()} {reduction} gradients ({args.ddp_bucket_cap_mb} MB buckets), "
                f"up to {args.batch_size * self.world_size * self.grad_accum_steps} clips/step"
            )
        if self.grad_accum_steps > 1:
            parts.append(f"grad accum x{self.grad_accum_steps}")
        if args.benchmark:
            parts.append(f"{BENCHMARK_WARMUP} warmup + {args.total_steps} timed steps, no saves")
        else:
            epochs = math.ceil(args.total_steps / steps_per_epoch)
            parts.append(f"{args.total_steps} total steps (~{epochs} epochs)")
            parts.append(f"saving every {args.save_every_steps} steps")
        options = []
        if args.v3_discriminator:
            options.append("v3 discriminator")
        if args.full_msd:
            options.append("full HiFi-GAN MSD")
        if args.multiscale_mel_loss:
            options.append("multiscale mel loss")
        if args.speaker_cond_lr_boost and rows > 1:
            options.append("speaker-cond LR boost")
        if args.torch_compile != "off":
            options.append(f"torch.compile {args.torch_compile}")
        if self.cuda_graphs:
            options.append("CUDA Graphs requested")
        if self.device.type == "cuda" and args.allow_tf32:
            options.append("TF32 allowed")
        if self.device.type == "cuda" and args.cudnn_benchmark:
            options.append("cuDNN autotuning")
        if args.pad_to_frames:
            options.append(f"padding to multiples of {args.pad_to_frames} frames")
        if args.max_batch_seconds:
            sizes = self.sampler.bucket_batch_sizes
            options.append(
                f"max {args.max_batch_seconds:g} s audio per batch ({min(sizes)}-{max(sizes)} clips)"
            )
        g_lr = self.optim_g.param_groups[0]["initial_lr"]
        d_lr = self.optim_d.param_groups[0]["initial_lr"]
        if math.isclose(g_lr, d_lr):
            options.append(f"lr {g_lr:g}")
        else:
            options.append(f"lr G {g_lr:g} / D {d_lr:g}")
        if args.grad_clip_norm > 0:
            options.append(f"grad clip {args.grad_clip_norm:g}")
        if args.warmup_steps:
            options.append(f"{args.warmup_steps} warmup steps")
        if self.lr_schedule is not None:
            schedule = self.lr_schedule
            end = min(schedule["final_ratio"], schedule["start_factor"])
            options.append(
                f"cosine LR {schedule['start_factor']:.3g}x to {end:.3g}x from step {schedule['start_step']}"
            )
        elif args.lr_decay_steps:
            options.append(f"lr_decay every {args.lr_decay_steps} steps")
        if self.ema is not None:
            options.append(f"generator EMA {args.ema_decay:g}")
        if self.cache_in_gpu:
            options.append("dataset cached in GPU")
        if args.checkpointing:
            options.append("checkpointing")
        if options:
            parts.append(", ".join(options))
        pretrained = [
            os.path.basename(path)
            for path in (args.pretrained_g, args.pretrained_d)
            if path not in ("", "None")
        ]
        if last_g:
            parts.append(
                f"resuming at step {self.global_step}, epoch {epoch} batch {start_batch + 1} of {len(self.sampler)}"
                + (" with a fresh optimizer state" if args.reset_optimizer else "")
            )
        elif pretrained:
            parts.append(f"from {' and '.join(pretrained)}")
        else:
            parts.append("from scratch")
        return " | ".join(parts)

    def update_postfix(self):
        text = f"epoch {self.epoch}"
        if self.logged_losses is not None:
            total, disc, mel = self.logged_losses
            text += f", g {total:.2f}, d {disc:.2f}, mel {mel:.2f}"
        self.progress.set_postfix_str(text, refresh=False)

    def build_data(self):
        from rvc.train.data_utils import (
            DistributedBucketSampler,
            TextAudioCollateMultiNSFsid,
            TextAudioLoaderMultiNSFsid,
        )

        data = self.config.data
        max_frames = int(self.args.max_batch_seconds * data.sample_rate / data.hop_length)
        is_zluda = (
            self.device.type == "cuda"
            and torch.cuda.get_device_name(self.device).endswith("[ZLUDA]")
        )
        self.defer_spec = (
            self.device.type == "cuda"
            and not self.cache_in_gpu
            and not is_zluda
            and (data.filter_length - data.hop_length) % 2 == 0
        )
        self.dataset = TextAudioLoaderMultiNSFsid(
            data, compute_spec=not self.defer_spec
        )
        self.collate = TextAudioCollateMultiNSFsid(
            defer_spec=self.defer_spec,
            filter_length=data.filter_length,
            hop_length=data.hop_length,
            pad_to_frames=self.args.pad_to_frames,
            max_frames=max_frames or None,
        )
        self.sampler = DistributedBucketSampler(
            self.dataset,
            self.args.batch_size,
            list(BUCKET_BOUNDARIES),
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
            max_frames=max_frames or None,
        )
        if len(self.sampler) < 3:
            print(
                "Not enough data present in the training set. Perhaps you forgot to slice the audio files in preprocess?"
            )
            sys.exit(1)
        if not self.cache_in_gpu:
            self.input_stream = (
                torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
            )
            self.loader = DataLoader(
                self.dataset,
                num_workers=self.workers,
                shuffle=False,
                pin_memory=self.device.type == "cuda",
                collate_fn=self.collate,
                batch_sampler=self.sampler,
                persistent_workers=True,
                # Each rank has its own pinned queue of padded audio and features.
                prefetch_factor=max(2, 8 // self.world_size),
            )

    def build_models(self, last_g, last_d=None):
        from rvc.algorithm.discriminators import MultiPeriodDiscriminator
        from rvc.algorithm.synthesizers import Synthesizer

        config, args = self.config, self.args
        resolve_discriminator_checkpoint(args, last_d, self.rank)
        if last_g:
            ckpt = torch.load(last_g, map_location="cpu", weights_only=True)
            spk_dim = ckpt["model"]["emb_g.weight"].shape[0]
            del ckpt
        else:
            spk_dim = int(read_model_info(args).get("speakers_id", config.model.spk_embed_dim))

        # Numeric folders keep their IDs, and filtering can leave gaps. Older
        # metadata only counted distinct speakers. Never shrink a resumed table.
        if self.dataset is not None:
            required = max(self.dataset.speaker_ids, default=-1) + 1
            spk_dim = max(spk_dim, required)
        # Initialize the full reference embedding before the v2 encoder and D
        # so single-speaker experiments consume the same seeded random draws.
        if args.vocoder == "HiFi-GAN" and not last_g:
            config.model.spk_embed_dim = max(config.model.spk_embed_dim, spk_dim)
        else:
            config.model.spk_embed_dim = spk_dim

        net_g = Synthesizer(
            config.data.filter_length // 2 + 1,
            self.segment_frames,
            **config.model,
            use_f0=True,
            sr=config.data.sample_rate,
            vocoder=args.vocoder,
            checkpointing=args.checkpointing,
            randomized=randomized,
        )
        if args.vocoder == "HiFi-GAN" and not last_g and args.pretrained_g in ("", "None"):
            # A near-zero source gain can suppress F0 and leave a 100 Hz frame-rate buzz.
            # Seed only the gain. The bias keeps its normal initialization and both train.
            torch.nn.init.constant_(net_g.dec.m_source.l_linear.weight, -0.8)
        if spk_dim < config.model.spk_embed_dim:
            net_g.emb_g = torch.nn.Embedding.from_pretrained(
                net_g.emb_g.weight[:spk_dim].detach().clone(), freeze=False
            )
            config.model.spk_embed_dim = spk_dim
        net_g = net_g.to(self.device)
        net_d = MultiPeriodDiscriminator(
            checkpointing=args.checkpointing,
            version=args.disc_version,
            full_msd=args.full_msd,
        ).to(self.device)
        if args.torch_compile != "off":
            if (
                self.cuda_graphs
                and self.grad_accum_steps > 1
                and args.torch_compile in ("decoder", "both")
                and self.rank == 0
            ):
                print(
                    "Disabling CUDA Graphs on the decoder during gradient accumulation "
                    "to avoid duplicate replay graphs and RNG divergence; using default torch.compile."
                )
            compile_models(
                net_g,
                net_d,
                args.torch_compile,
                self.cuda_graphs,
                decoder_cuda_graphs=self.decoder_cuda_graphs,
            )

        if bf16_adamw and args.train_dtype == torch.bfloat16:
            from rvc.train.anyprecision_optimizer import AnyPrecisionAdamW

            optimizer = AnyPrecisionAdamW
            options = {}
        else:
            optimizer = torch.optim.AdamW
            options = {"fused": self.device.type == "cuda"}
        base_lr = (
            args.learning_rate
            if args.learning_rate is not None
            else config.train.learning_rate
        )
        default_d_ratio = float(getattr(config.train, "d_lr_ratio", d_lr_coeff))
        d_ratio = args.d_lr_ratio if args.d_lr_ratio is not None else default_d_ratio
        adam_eps = float(config.train.eps)
        self.optim_g = optimizer(
            build_optimizer_param_groups(
                net_g,
                split_speaker_cond=(
                    args.speaker_cond_lr_boost and config.model.spk_embed_dim > 1
                ),
            ),
            base_lr * g_lr_coeff,
            betas=config.train.betas,
            eps=adam_eps,
            **options,
        )
        self.optim_d = optimizer(
            build_optimizer_param_groups(net_d),
            base_lr * d_ratio,
            betas=config.train.betas,
            eps=adam_eps,
            **options,
        )
        if args.multiscale_mel_loss:
            self.fn_mel_loss = MultiScaleMelSpectrogramLoss(
                sample_rate=config.data.sample_rate
            )
        else:
            self.fn_mel_loss = torch.nn.L1Loss()

        if self.world_size > 1:
            bucket_cap_mb = getattr(args, "ddp_bucket_cap_mb", DEFAULT_DDP_BUCKET_CAP_MB)
            net_g = wrap_ddp(
                net_g,
                self.device,
                args.reduce_dtype,
                bucket_cap_mb=bucket_cap_mb,
                static_graph=self.grad_accum_steps == 1,
            )
            net_d = wrap_ddp(
                net_d,
                self.device,
                args.reduce_dtype,
                bucket_cap_mb=bucket_cap_mb,
                static_graph=False,
            )
        self.net_g, self.net_d = net_g, net_d
        self.freeze_discriminator = self.device.type == "cuda" or self.world_size > 1
        self.net_d_for_generator = (
            net_d.module if self.freeze_discriminator and hasattr(net_d, "module") else net_d
        )

        scaler_enabled = self.device.type == "cuda" and args.train_dtype == torch.float16
        self.scaler_d = torch.amp.GradScaler(
            init_scale=FP16_D_INIT_SCALE, enabled=scaler_enabled
        )
        self.scaler_g = torch.amp.GradScaler(
            init_scale=FP16_G_INIT_SCALE, enabled=scaler_enabled
        )
        self.scaler = self.scaler_g

    def restore(self, last_g, last_d):
        if last_g or last_d:
            try:
                if not (last_g and last_d):
                    raise FileNotFoundError(
                        "resuming needs a G_*.pth and a D_*.pth checkpoint with the same suffix"
                    )
                reset = self.args.reset_optimizer
                _, _, _, _, d_scaler_dict, d_extra = load_checkpoint(
                    last_d, self.net_d, self.optim_d, reset_state=reset
                )
                _, _, _, epoch, g_scaler_dict, extra = load_checkpoint(
                    last_g, self.net_g, self.optim_g, reset_state=reset
                )
            except Exception as e:
                print(f"Could not resume from the checkpoints in {self.args.experiment_dir}: {e}")
                print("Fix or remove them, or enable cleanup to start over from the pretrained models.")
                sys.exit(1)
            if not reset:
                d_loaded = self._restore_grad_scaler(
                    self.scaler_d, d_scaler_dict, "D", FP16_D_INIT_SCALE
                )
                g_loaded = self._restore_grad_scaler(
                    self.scaler_g, g_scaler_dict, "G", FP16_G_INIT_SCALE
                )
                if not g_loaded and d_loaded:
                    self._restore_grad_scaler(
                        self.scaler_g, d_scaler_dict, "G", FP16_G_INIT_SCALE
                    )
            step = extra.get("step")
            if d_extra.get("step") not in (None, step):
                print(
                    f"{os.path.basename(last_d)} was saved at step {d_extra['step']}, "
                    f"but {os.path.basename(last_g)} at step {step}."
                )
            start_batch = extra.get("epoch_step")
            if start_batch is None or start_batch >= len(self.sampler):
                epoch, start_batch = epoch + 1, 0
            self.global_step = (
                int(step)
                if step is not None
                else (epoch - 1) * len(self.sampler) + start_batch
            )
            self._disc_jitter_rng.manual_seed(
                int(self.config.train.seed)
                + int(self.rank)
                + int(self.global_step) * 1009
            )
            self.pending_rng = extra.get("rng")
            return epoch, int(start_batch), extra

        self.load_pretrained(self.net_g, self.args.pretrained_g, "G", match_speakers=True)
        self.load_pretrained(self.net_d, self.args.pretrained_d, "D")
        return 1, 0, {}

    def _restore_grad_scaler(self, scaler, state_dict, label, init_scale):
        """Load a saved GradScaler state dict only if its fields are finite and valid."""
        if not scaler.is_enabled() or not state_dict:
            return False
        try:
            scale = float(state_dict["scale"])
            growth_factor = float(state_dict["growth_factor"])
            backoff_factor = float(state_dict["backoff_factor"])
            growth_interval = int(state_dict["growth_interval"])
            growth_tracker = int(state_dict["_growth_tracker"])
        except (KeyError, TypeError, ValueError):
            if self.rank == 0:
                print(
                    f"Ignoring malformed FP16 scaler state for {label}; "
                    f"restarting scale at {init_scale:g}."
                )
            return False
        if (
            not math.isfinite(scale)
            or scale <= 0.0
            or not math.isfinite(growth_factor)
            or growth_factor <= 1.0
            or not math.isfinite(backoff_factor)
            or not (0.0 < backoff_factor < 1.0)
            or growth_interval < 1
            or growth_tracker < 0
        ):
            if self.rank == 0:
                print(
                    f"Ignoring invalid FP16 scaler state for {label} (scale={scale:g}); "
                    f"restarting scale at {init_scale:g}."
                )
            return False
        clamped_scale = min(max(scale, FP16_MIN_SCALE), FP16_MAX_SCALE)
        if clamped_scale != scale and self.rank == 0:
            print(
                f"Clamping restored FP16 scaler for {label} from {scale:g} to {clamped_scale:g}."
            )
        scaler.load_state_dict(
            {
                "scale": clamped_scale,
                "growth_factor": growth_factor,
                "backoff_factor": backoff_factor,
                "growth_interval": growth_interval,
                "_growth_tracker": growth_tracker,
            }
        )
        return True

    def rng_state(self):
        state = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.device)
        return state

    def restore_rng(self, state):
        if isinstance(state, list):
            state = state[self.rank] if self.rank < len(state) else None
        elif self.rank:
            state = None
        if not state:
            return
        try:
            torch.set_rng_state(state["cpu"])
            if self.device.type == "cuda" and "cuda" in state:
                torch.cuda.set_rng_state(state["cuda"], self.device)
        except (KeyError, RuntimeError, TypeError) as e:
            print(f"Could not restore the random number generator state: {e}")

    def build_lr_schedule(self, saved):
        target = {
            "total_steps": self.args.total_steps,
            "final_ratio": self.args.lr_final_ratio,
        }
        if saved and all(saved.get(key) == value for key, value in target.items()):
            self.lr_schedule = saved
            return
        start_factor = 1.0
        if self.global_step:
            group = self.optim_g.param_groups[0]
            start_factor = min(
                1.0,
                group["lr"] / group["initial_lr"] / self.warmup_ramp(self.global_step - 1),
            )
        self.lr_schedule = dict(
            target,
            start_step=max(self.global_step, self.args.warmup_steps),
            start_factor=start_factor,
        )

    def build_ema(self, last_g, ema_state):
        self.ema = GeneratorEMA(self.generator(), self.args.ema_decay)
        if ema_state is not None:
            try:
                self.ema.load_state_dict(ema_state)
                return
            except Exception as e:
                print(f"Could not restore the generator EMA from {last_g}: {e}")
        if last_g:
            print("Starting the generator EMA from the resumed weights.")

    def load_pretrained(self, net, path, label, match_speakers=False):
        if path in ("", "None"):
            return
        target = net.module if hasattr(net, "module") else net
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)["model"]
            if match_speakers:
                if "emb_g.weight" not in ckpt:
                    raise KeyError("The pretrained generator has no speaker embedding.")
                saved = ckpt["emb_g.weight"]
                fresh = target.emb_g.weight.detach().cpu().clone()
                if saved.ndim != 2 or saved.shape[1] != fresh.shape[1]:
                    raise ValueError(
                        f"Incompatible pretrained speaker embedding {tuple(saved.shape)} "
                        f"for {tuple(fresh.shape)}."
                    )
                if fresh.shape[0] == 1 and saved.shape[0] > 0:
                    saved_f = saved.detach().float()
                    row_norms = saved_f.norm(dim=1)
                    finite_norms = row_norms[torch.isfinite(row_norms) & (row_norms > 0)]
                    mean_vec = saved_f.mean(dim=0, keepdim=True)
                    mean_norm = mean_vec.norm(dim=1, keepdim=True)
                    if (
                        finite_norms.numel() > 0
                        and torch.isfinite(mean_norm).all()
                        and mean_norm.item() > 1e-6
                    ):
                        target_norm = finite_norms.median()
                        fresh = (mean_vec * (target_norm / mean_norm)).to(dtype=fresh.dtype)
                ckpt["emb_g.weight"] = fresh
            target.load_state_dict(ckpt)
            del ckpt
        except Exception as e:
            print(
                "The parameters of the pretrain model such as the sample rate or architecture do not match the selected model."
            )
            print(e)
            sys.exit(1)

    def autocast(self):
        return torch.amp.autocast(
            device_type="cuda", enabled=self.use_amp, dtype=self.args.train_dtype
        )

    def batches(self):
        if not self.cache_in_gpu:
            pending_events = []
            for batch in self.loader:
                frame_count_cpu = float(batch[5].sum().item())
                if self.input_stream is None:
                    yield [tensor.to(self.device) for tensor in batch], frame_count_cpu
                    continue
                # Keep at most one prefetched batch ahead on GPU to bound VRAM
                # while overlapping H2D transfer with the previous step's compute.
                if len(pending_events) >= 2:
                    self.input_stream.wait_event(pending_events.pop(0))
                compute = torch.cuda.current_stream(self.device)
                with torch.cuda.stream(self.input_stream):
                    inputs = [tensor.to(self.device, non_blocking=True) for tensor in batch]
                compute.wait_stream(self.input_stream)
                for tensor in inputs:
                    tensor.record_stream(compute)
                yield inputs, frame_count_cpu
                done = torch.cuda.Event()
                done.record(compute)
                pending_events.append(done)
            return
        if self.cache is None:
            loader = DataLoader(
                self.dataset, batch_size=None, num_workers=self.workers, pin_memory=True
            )
            self.cache = [
                tuple(tensor.to(self.device, non_blocking=True) for tensor in item)
                for item in loader
            ]
        for indices in self.sampler:
            batch = self.collate([self.cache[index] for index in indices])
            frame_count_cpu = float(batch[5].sum().item())
            yield [tensor.to(self.device, non_blocking=True) for tensor in batch], frame_count_cpu

    def train_epoch(self, epoch, start_batch):
        self.sampler.set_epoch(epoch, start_batch)
        self.net_g.train()
        self.net_d.train()
        self.epoch = epoch
        self.epoch_step = start_batch
        self.update_postfix()
        total_batches = len(self.sampler)
        micro = 0
        micro_target = min(self.grad_accum_steps, max(1, total_batches - self.epoch_step))
        for batch, frame_count_cpu in self.batches():
            if self.pending_rng is not None:
                self.restore_rng(self.pending_rng)
                self.pending_rng = None
            if micro == 0:
                self.set_learning_rate(epoch)
                micro_target = min(
                    self.grad_accum_steps, max(1, total_batches - self.epoch_step)
                )
            if self.grad_accum_steps == 1:
                self.train_step(batch, frame_count_cpu=frame_count_cpu)
                stepped = True
            else:
                stepped = self.train_micro_step(
                    batch,
                    micro,
                    micro_target,
                    frame_count_cpu=frame_count_cpu,
                )
                micro = 0 if stepped else micro + 1
            self.epoch_step += 1
            if not stepped:
                continue
            self.progress.update(1)
            final = self.global_step >= self.args.total_steps
            if final or self.global_step % self.args.save_every_steps == 0:
                self.save(epoch, final)
            if final:
                break

    def warmup_ramp(self, step):
        warmup = self.args.warmup_steps
        return (step + 1) / warmup if step < warmup else 1.0

    def exponential_factor(self, epoch, step):
        args, decay = self.args, self.config.train.lr_decay
        if args.lr_decay_steps:
            return decay ** (max(0, step - args.warmup_steps) / args.lr_decay_steps)
        return decay ** (epoch - 1)

    def cosine_factor(self, step):
        schedule = self.lr_schedule
        start, start_factor = schedule["start_step"], schedule["start_factor"]
        end = min(schedule["final_ratio"], start_factor)
        span = schedule["total_steps"] - 1 - start
        if span <= 0:
            progress = 0.0 if step < start else 1.0
        else:
            progress = min(1.0, max(0, step - start) / span)
        return end + (start_factor - end) * 0.5 * (1 + math.cos(math.pi * progress))

    def set_learning_rate(self, epoch):
        step = self.global_step
        if self.lr_schedule is not None:
            factor = self.cosine_factor(step)
        else:
            factor = self.exponential_factor(epoch, step)
        factor *= self.warmup_ramp(step)
        for optimizer in (self.optim_g, self.optim_d):
            for group in optimizer.param_groups:
                boost = speaker_cond_lr_multiplier(step, group.get("lr_role"))
                group["lr"] = group["initial_lr"] * factor * boost

    def _grads_finite(self, norm):
        if not isinstance(norm, torch.Tensor):
            return math.isfinite(norm)
        finite = torch.isfinite(norm)
        if self.world_size > 1:
            flag = finite.to(dtype=torch.int32)
            if dist.get_backend() == "gloo" and flag.is_cuda:
                flag = flag.cpu()
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            return bool(flag.item())
        return bool(finite.item())

    def finish_optimizer_step(
        self,
        optimizer,
        net,
        log_grad_norm,
        update_scaler,
        before_step=None,
        before_clip=None,
        label="model",
        scaler=None,
    ):
        scaler = self.scaler if scaler is None else scaler
        norm = None
        clip_norm = self.args.grad_clip_norm
        scaler_enabled = scaler.is_enabled()
        check_finite = not scaler_enabled and not self.args.benchmark

        if scaler_enabled:
            if clip_norm > 0:
                scaler.unscale_(optimizer)
                if log_grad_norm and before_clip is not None:
                    before_clip()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(),
                    clip_norm,
                    error_if_nonfinite=False,
                    foreach=None,
                )
            elif log_grad_norm:
                scaler.unscale_(optimizer)
                if before_clip is not None:
                    before_clip()
                norm = commons.grad_norm(net.parameters())
            if before_step is not None:
                before_step()
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            if update_scaler:
                scaler.update()
            scale_after = scaler.get_scale()
            stepped = (
                (scale_after >= scale_before and scale_before > 0)
                if update_scaler
                else True
            )
            if update_scaler:
                if not math.isfinite(scale_after) or scale_after < FP16_MIN_SCALE:
                    scaler.update(FP16_MIN_SCALE)
                    scale_after = FP16_MIN_SCALE
                elif scale_after > FP16_MAX_SCALE:
                    scaler.update(FP16_MAX_SCALE)
                    scale_after = FP16_MAX_SCALE
            if not stepped:
                self._skipped_steps[label] += 1
                skipped = self._skipped_steps[label]
                if self.rank == 0 and (skipped <= 10 or skipped % 50 == 0):
                    print(
                        f"Skipped {label} step {self.global_step + 1} due to FP16 overflow "
                        f"(scale {scale_before:g} -> {scale_after:g}) "
                        f"[total skipped: {skipped}]."
                    )
            return norm if log_grad_norm else None, stepped

        if clip_norm > 0 or log_grad_norm or check_finite:
            params = [p for p in net.parameters() if p.grad is not None]
            norm = (
                commons.grad_norm(params)
                if params
                else torch.tensor(0.0, device=self.device)
            )
            if log_grad_norm and before_clip is not None:
                before_clip()
            if check_finite and not self._grads_finite(norm):
                optimizer.zero_grad(set_to_none=True)
                self._skipped_steps[label] += 1
                skipped = self._skipped_steps[label]
                if self.rank == 0 and (skipped <= 10 or skipped % 50 == 0):
                    value = norm.item() if isinstance(norm, torch.Tensor) else norm
                    print(
                        f"Skipping {label} step {self.global_step + 1}: "
                        f"non-finite gradient norm ({value}) [total skipped: {skipped}]."
                    )
                return norm if log_grad_norm else None, False
            if clip_norm > 0 and params:
                if hasattr(torch.nn.utils, "clip_grads_with_norm_"):
                    torch.nn.utils.clip_grads_with_norm_(
                        params, clip_norm, norm, foreach=None
                    )
                else:
                    torch.nn.utils.clip_grad_norm_(
                        params, clip_norm, error_if_nonfinite=False, foreach=None
                    )
        if before_step is not None:
            before_step()
        optimizer.step()
        return norm if log_grad_norm else None, True

    def mel_loss(self, wave, y_hat, spec, ids_slice):
        config = self.config
        if self.args.multiscale_mel_loss:
            return self.fn_mel_loss(wave, y_hat) * config.train.c_mel / 3.0
        wave_mel = spec_to_mel_torch(
            commons.slice_segments(spec, ids_slice, self.segment_frames, dim=3),
            config.data.filter_length,
            config.data.n_mel_channels,
            config.data.sample_rate,
            config.data.mel_fmin,
            config.data.mel_fmax,
        )
        y_hat_mel = mel_spectrogram_torch(
            y_hat.float().squeeze(1),
            config.data.filter_length,
            config.data.n_mel_channels,
            config.data.sample_rate,
            config.data.hop_length,
            config.data.win_length,
            config.data.mel_fmin,
            config.data.mel_fmax,
        )
        return self.fn_mel_loss(wave_mel, y_hat_mel) * config.train.c_mel

    def prepare_spec(self, spec, spec_lengths):
        if not self.defer_spec:
            return spec
        data = self.config.data
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            spec = spectrogram_torch(
                spec.squeeze(1).float(),
                data.filter_length,
                data.hop_length,
                data.win_length,
                center=False,
                padded=True,
            )
            mask = commons.sequence_mask(spec_lengths, spec.size(2)).unsqueeze(1).to(spec.dtype)
            return spec * mask

    def start_frame_count_sync(self, spec_lengths, frame_count_cpu=None):
        if self.world_size <= 1:
            return None
        # On Gloo (Windows/CPU), sum spec_lengths on CPU before H2D transfer so we
        # never force a blocking GPU-to-CPU sync at the start of a step.
        if dist.get_backend() == "gloo":
            if frame_count_cpu is not None:
                frame_count = torch.tensor(frame_count_cpu, dtype=torch.float32)
            else:
                frame_count = spec_lengths.sum(dtype=torch.float32).cpu()
        else:
            frame_count = spec_lengths.sum(dtype=torch.float32)
        return frame_count, dist.all_reduce(frame_count, async_op=True)

    def finish_frame_count_sync(self, frame_state):
        if frame_state is None:
            return None
        frame_count, frame_work = frame_state
        frame_work.wait()
        # DDP averages gradients, so divide by the mean frame count per rank.
        if frame_count.device != self.device:
            return frame_count.div_(self.world_size).to(self.device)
        return frame_count.div_(self.world_size)

    def generator_forward(self, batch, generator, audio_only=False, spec_prepared=False):
        phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, _, sid = batch
        if not spec_prepared:
            spec = self.prepare_spec(spec, spec_lengths)
        if self.cuda_graphs:
            # All compiled calls for one crop share a lifetime through backward.
            torch.compiler.cudagraph_mark_step_begin()
        with self.autocast():
            inputs = (phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid)
            if audio_only and randomized and hasattr(generator, "discriminator_audio"):
                y_hat, ids_slice = generator.discriminator_audio(*inputs)
            else:
                y_hat, ids_slice, _, z_mask, latent = generator(*inputs)
            if self.decoder_cuda_graphs:
                # Keep the waveform alive through both discriminator calls.
                y_hat = y_hat.clone()
            if randomized:
                wave = commons.slice_segments(
                    wave,
                    ids_slice * self.config.data.hop_length,
                    self.config.train.segment_size,
                    dim=3,
                )
        if audio_only:
            return wave, y_hat
        return wave, y_hat, spec, ids_slice, z_mask, latent

    def discriminator_objective(self, wave, y_hat, return_r1=False):
        wave_d, y_hat_d = jitter_discriminator_pair(
            wave, y_hat, generator=self._disc_jitter_rng
        )
        with self.autocast():
            real, fake, _, _ = self.net_d(wave_d, y_hat_d.detach())
        adv_loss = discriminator_loss(real, fake, return_details=False)[0]
        if not return_r1:
            return adv_loss
        r1 = msd0_r1_penalty(self.discriminator(), wave_d)
        if r1 is not None:
            self._last_msd0_r1 = r1.detach()
        return adv_loss, r1

    def generator_objective(self, generated, frame_count, clip_weight):
        wave, y_hat, spec, ids_slice, z_mask, (_, z_p, m_p, logs_p, _, logs_q) = generated
        # Build the mel branch first to match RVC's waveform gradient accumulation order.
        loss_mel = self.mel_loss(wave, y_hat, spec, ids_slice)
        wave_d, y_hat_d = jitter_discriminator_pair(
            wave, y_hat, generator=self._disc_jitter_rng
        )
        with self.autocast():
            _, fake, fmap_r, fmap_g = self.net_d_for_generator(wave_d, y_hat_d)

        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask, frame_count) * self.config.train.c_kl
        loss_fm = feature_loss(fmap_r, fmap_g)
        loss_gen = generator_loss(fake)[0]
        loss_eo = upsample_anti_imaging_loss(self.generator())
        if loss_eo is not None:
            loss_eo = loss_eo * UPSAMPLE_EO_WEIGHT
        loss_mir, mir_raw = nyquist_mirror_loss(y_hat, wave, return_raw=True)
        self._last_nyquist_mirror = mir_raw
        loss_mir = loss_mir * NYQUIST_MIRROR_WEIGHT
        # KL already uses the whole update's valid frame count. The other
        # losses are per-clip means, including when buckets have different sizes.
        if clip_weight != 1.0:
            loss_mel = loss_mel * clip_weight
            loss_fm = loss_fm * clip_weight
            loss_gen = loss_gen * clip_weight
            if loss_eo is not None:
                loss_eo = loss_eo * clip_weight
            loss_mir = loss_mir * clip_weight
        total = loss_gen + loss_fm + loss_mel + loss_kl + loss_mir
        if loss_eo is not None:
            total = total + loss_eo
        return total, loss_gen, loss_fm, loss_mel, loss_kl

    def train_step(self, batch, frame_count_cpu=None):
        self._train_batches([batch], frame_count_cpu)

    def train_micro_step(self, batch, micro_index, total_micro_steps, frame_count_cpu=None):
        # Buffer inputs so both passes can use the group's true clip and frame counts.
        if micro_index == 0:
            self._micro_batches.clear()
            self.last_batch = None
        self._micro_batches.append((batch, frame_count_cpu))
        if micro_index + 1 < total_micro_steps:
            return False

        batches, counts = zip(*self._micro_batches)
        self._micro_batches.clear()
        self._train_batches(batches, None if None in counts else sum(counts))
        return True

    @staticmethod
    def _sync_context(model, last):
        if last or not hasattr(model, "no_sync"):
            return nullcontext()
        return model.no_sync()

    def _train_batches(self, batches, frame_count_cpu):
        self.last_batch = None
        log_grad_norms = (
            not self.args.benchmark
            and self.rank == 0
            and (self.global_step + 1) % self.log_interval == 0
        )
        accumulating = len(batches) > 1
        lengths = torch.cat([b[5] for b in batches]) if accumulating else batches[0][5]
        frame_state = self.start_frame_count_sync(lengths, frame_count_cpu)
        clips = sum(b[0].size(0) for b in batches)
        weights = [b[0].size(0) / clips for b in batches]
        spec_prepared = False
        if accumulating and self.defer_spec:
            # Compute deferred GPU STFT once per micro-batch instead of repeating it during replay.
            batches = [
                (*b[:4], self.prepare_spec(b[4], b[5]), *b[5:]) for b in batches
            ]
            spec_prepared = True

        # A single batch can reuse its generator graph. For accumulation, replay
        # the same crops, dropout and vocoder noise after updating D. Fork only
        # this rank's RNGs so the extra forward doesn't advance training RNG.
        self.optim_g.zero_grad(set_to_none=True)
        single_output = None if accumulating else self.generator_forward(batches[0], self.net_g)
        disc_sub_grad_norms = {}

        def _capture_disc_sub_norms():
            disc = self.discriminator()
            subs = getattr(disc, "discriminators", None)
            if not subs:
                return
            scale_params = [
                p
                for sub in subs
                if sub.__class__.__name__ == "DiscriminatorS"
                for p in sub.parameters()
            ]
            period_params = [
                p
                for sub in subs
                if sub.__class__.__name__ == "DiscriminatorP"
                for p in sub.parameters()
            ]
            res_params = [
                p
                for sub in subs
                if sub.__class__.__name__ == "DiscriminatorR"
                for p in sub.parameters()
            ]
            if scale_params:
                disc_sub_grad_norms["grad/norm_d_scale"] = commons.grad_norm(scale_params)
            if period_params:
                disc_sub_grad_norms["grad/norm_d_period"] = commons.grad_norm(period_params)
            if res_params:
                disc_sub_grad_norms["grad/norm_d_res"] = commons.grad_norm(res_params)

        for discriminator_step in range(d_step_per_g_step):
            last_d = discriminator_step + 1 == d_step_per_g_step
            apply_r1 = last_d and (self.global_step + 1) % MSD0_R1_INTERVAL == 0
            self.optim_d.zero_grad(set_to_none=True)
            disc_losses = []
            replay = (
                torch.random.fork_rng(
                    devices=[] if self.device.type == "cpu" else [self.device],
                    device_type=self.device.type,
                )
                if accumulating else nullcontext()
            )
            with replay:
                for i, batch in enumerate(batches):
                    if accumulating:
                        with torch.no_grad():
                            wave, y_hat = self.generator_forward(
                                batch,
                                self.generator(),
                                audio_only=True,
                                spec_prepared=spec_prepared,
                            )
                    else:
                        wave, y_hat = single_output[:2]
                    with self._sync_context(self.net_d, i == len(batches) - 1):
                        if apply_r1:
                            adv_loss, r1 = self.discriminator_objective(
                                wave, y_hat, return_r1=True
                            )
                            loss = (
                                adv_loss
                                + (0.5 * MSD0_R1_GAMMA * MSD0_R1_INTERVAL) * r1
                                if r1 is not None
                                else adv_loss
                            )
                        else:
                            adv_loss = self.discriminator_objective(wave, y_hat)
                            loss = adv_loss
                        if accumulating:
                            loss = loss * weights[i]
                            adv_loss = adv_loss * weights[i]
                        self.scaler_d.scale(loss).backward()
                    disc_losses.append(adv_loss.detach())
            grad_norm_d, _ = self.finish_optimizer_step(
                self.optim_d,
                self.net_d,
                log_grad_norms and last_d,
                update_scaler=True,
                before_clip=_capture_disc_sub_norms if (log_grad_norms and last_d) else None,
                label="D",
                scaler=self.scaler_d,
            )

        self.optim_d.zero_grad(set_to_none=True)
        frame_count = self.finish_frame_count_sync(frame_state)
        if accumulating and frame_count is None:
            frame_count = lengths.sum(dtype=torch.float32)

        # Every generator gradient must see the updated discriminator.
        if self.freeze_discriminator:
            self.net_d.requires_grad_(False)
        try:
            losses = None
            for i, batch in enumerate(batches):
                with self._sync_context(self.net_g, i == len(batches) - 1):
                    generated = (
                        self.generator_forward(
                            batch, self.net_g, spec_prepared=spec_prepared
                        )
                        if accumulating
                        else single_output
                    )
                    total, adv, fm, mel, kl = self.generator_objective(
                        generated, frame_count, weights[i]
                    )
                    self.scaler_g.scale(total).backward()
                if not self.args.benchmark:
                    values = torch.stack(
                        [t.detach() for t in (total, disc_losses[i], adv, fm, mel, kl)]
                    ).float()
                    losses = values if losses is None else losses + values
                    if i == len(batches) - 1:
                        spec, ids_slice = generated[2:4]
                        self.last_batch = (spec, ids_slice, generated[1].detach())
                del generated
        finally:
            if self.freeze_discriminator:
                self.net_d.requires_grad_(True)

        grad_norm_g, g_stepped = self.finish_optimizer_step(
            self.optim_g,
            self.net_g,
            log_grad_norms,
            update_scaler=True,
            before_step=self.exporter.wait_for_staging if self.exporter else None,
            label="G",
            scaler=self.scaler_g,
        )
        if self.ema is not None and g_stepped:
            self.ema.update()
        self.global_step += 1
        if not self.args.benchmark:
            self.record_losses(losses, (grad_norm_d, grad_norm_g), disc_sub_grad_norms)

    @staticmethod
    def _effective_conv_weight_2d(conv):
        """Read a conv layer's effective weight reshaped to 2D."""
        plist = getattr(getattr(conv, "parametrizations", None), "weight", None)
        if plist is not None and hasattr(plist, "original0") and hasattr(plist, "original1"):
            g = plist.original0.detach().float()
            v = plist.original1.detach().float()
            v_flat = v.reshape(v.shape[0], -1)
            v_norm = torch.linalg.vector_norm(v_flat, dim=1, keepdim=True).clamp(min=1e-12)
            return v_flat * (g.reshape(v.shape[0], 1) / v_norm)
        w = conv.weight.detach().float()
        return w.reshape(w.shape[0], -1)

    @staticmethod
    def _conv_sv1_and_eff_rank(w_2d):
        """Estimate top singular value and effective rank deterministically (zero RNG mutation)."""
        row_sq = w_2d.pow(2).sum(dim=1)
        frob2 = row_sq.sum()
        v = w_2d[row_sq.argmax()]
        v = v / v.norm().clamp(min=1e-12)
        for _ in range(15):
            u = torch.mv(w_2d, v)
            u = u / u.norm().clamp(min=1e-12)
            v = torch.mv(w_2d.t(), u)
            v = v / v.norm().clamp(min=1e-12)
        sv1 = torch.mv(w_2d, v).norm()
        return sv1, frob2 / sv1.pow(2).clamp(min=1e-12)

    @classmethod
    @torch.no_grad()
    def _discriminator_diagnostics(cls, disc):
        """Track DiscriminatorP and MSD-0 final-layer top singular value and effective rank."""
        subs = getattr(disc, "discriminators", ())
        sv1_values = []
        eff_rank_values = []
        for sub in subs:
            if sub.__class__.__name__ != "DiscriminatorP" or not getattr(sub, "convs", None):
                continue
            sv1, eff_rank = cls._conv_sv1_and_eff_rank(
                cls._effective_conv_weight_2d(sub.convs[-1])
            )
            sv1_values.append(sv1)
            eff_rank_values.append(eff_rank)
        out = {}
        if sv1_values:
            stats = torch.stack(
                (torch.stack(sv1_values).max(), torch.stack(eff_rank_values).min())
            ).cpu().tolist()
            out["diag/disc_p_convs4_sv1"] = float(stats[0])
            out["diag/disc_p_convs4_eff_rank"] = float(stats[1])
        if subs and subs[0].__class__.__name__ == "DiscriminatorS" and getattr(subs[0], "convs", None):
            msd0_sv1, msd0_rank = cls._conv_sv1_and_eff_rank(
                cls._effective_conv_weight_2d(subs[0].convs[-1])
            )
            msd0_stats = torch.stack((msd0_sv1, msd0_rank)).cpu().tolist()
            out["diag/msd0_conv_last_sv1"] = float(msd0_stats[0])
            out["diag/msd0_conv_last_eff_rank"] = float(msd0_stats[1])
        return out

    def record_losses(self, losses, grad_norms, extra_grad_norms=None):
        loss_vec = (
            losses.detach().float()
            if isinstance(losses, torch.Tensor)
            else torch.stack([loss.detach() for loss in losses]).float()
        )
        # Skip non-finite vectors without a per-step CPU sync so one overflowed
        # micro-batch cannot poison TensorBoard averages for the whole log window.
        finite = torch.isfinite(loss_vec).all()
        self.loss_sums.add_(torch.where(finite, loss_vec, torch.zeros_like(loss_vec)))
        self.batch_count.add_(finite.to(self.batch_count.dtype))
        if self.global_step % self.log_interval != 0:
            return
        totals = torch.cat((self.loss_sums, self.batch_count))
        if self.world_size > 1:
            if dist.get_backend() == "gloo" and totals.is_cuda:
                totals = totals.cpu()
            dist.reduce(totals, dst=0, op=dist.ReduceOp.SUM)
        if self.rank == 0:
            finite_count = float(totals[-1].item())
            gradient_values = [
                float(value.item()) if isinstance(value, torch.Tensor) else float(value)
                for value in grad_norms
            ]
            scalars = {
                "learning_rate": self.optim_g.param_groups[0]["lr"],
                "grad/norm_d": gradient_values[0],
                "grad/norm_g": gradient_values[1],
            }
            if finite_count > 0:
                loss_values = (totals[:-1] / finite_count).cpu().tolist()
                self.logged_losses = (loss_values[0], loss_values[1], loss_values[4])
                self.update_postfix()
                scalars.update(
                    {
                        "loss/g/total": loss_values[0],
                        "loss/d/adv": loss_values[1],
                        "loss/g/adv": loss_values[2],
                        "loss/g/fm": loss_values[3],
                        "loss/g/mel": loss_values[4],
                        "loss/g/kl": loss_values[5],
                    }
                )
            if extra_grad_norms:
                for key, value in extra_grad_norms.items():
                    scalars[key] = (
                        float(value.item()) if isinstance(value, torch.Tensor) else float(value)
                    )
            scalars.update(self._discriminator_diagnostics(self.discriminator()))
            if self._last_msd0_r1 is not None:
                scalars["diag/msd0_r1"] = float(self._last_msd0_r1.item())
            with torch.no_grad():
                eo_val = upsample_anti_imaging_loss(self.generator())
            if eo_val is not None:
                scalars["diag/g_ups_last_eo"] = float(eo_val.item())
            if self._last_nyquist_mirror is not None:
                scalars["diag/g_nyquist_mirror"] = float(self._last_nyquist_mirror.item())
            if self.scaler_d.is_enabled():
                scalars["diag/fp16_scale_d"] = float(self.scaler_d.get_scale())
                scalars["diag/fp16_scale_g"] = float(self.scaler_g.get_scale())
            if self.last_batch is not None:
                y_hat = self.last_batch[2]
                if torch.isfinite(y_hat).all():
                    scalars["diag/g_dc_abs"] = float(
                        y_hat.float().mean(dim=-1).abs().mean().item()
                    )
            summarize(
                writer=self.writer,
                global_step=self.global_step,
                scalars=scalars,
            )
        self.loss_sums.zero_()
        self.batch_count.zero_()

    def generator(self):
        return self.net_g.module if hasattr(self.net_g, "module") else self.net_g

    def discriminator(self):
        return self.net_d.module if hasattr(self.net_d, "module") else self.net_d

    def export_state_dict(self):
        return self.ema.weights if self.ema is not None else self.generator().state_dict()

    def weights_path(self, epoch):
        return os.path.join(
            self.args.experiment_dir,
            f"{self.args.model_name}_{epoch}e_{self.global_step}s.pth",
        )

    def export_arguments(self, epoch):
        return dict(
            sr=self.config.data.sample_rate,
            name=self.args.model_name,
            epoch=epoch,
            step=self.global_step,
            hps=self.config,
            vocoder=self.args.vocoder,
            version=self.args.version,
            verbose=False,
        )

    def summarize_mels(self, spec, ids_slice, y_hat):
        config = self.config
        mel = spec_to_mel_torch(
            spec,
            config.data.filter_length,
            config.data.n_mel_channels,
            config.data.sample_rate,
            config.data.mel_fmin,
            config.data.mel_fmax,
        )
        y_mel = (
            commons.slice_segments(mel, ids_slice, self.segment_frames, dim=3)
            if randomized
            else mel
        )
        y_hat_mel = mel_spectrogram_torch(
            y_hat.float().squeeze(1),
            config.data.filter_length,
            config.data.n_mel_channels,
            config.data.sample_rate,
            config.data.hop_length,
            config.data.win_length,
            config.data.mel_fmin,
            config.data.mel_fmax,
        )
        summarize(
            writer=self.writer,
            global_step=self.global_step,
            images={
                "slice/mel_org": plot_spectrogram_to_numpy(y_mel[0].data.cpu().numpy()),
                "slice/mel_gen": plot_spectrogram_to_numpy(y_hat_mel[0].data.cpu().numpy()),
                "all/mel": plot_spectrogram_to_numpy(mel[0].data.cpu().numpy()),
            },
        )

    def save(self, epoch, final):
        rng = [self.rng_state()]
        if self.world_size > 1:
            gathered = [None] * self.world_size if self.rank == 0 else None
            dist.gather_object(rng[0], gathered, dst=0)
            rng = gathered
        if self.rank != 0:
            return
        args = self.args
        if self.last_batch is not None and torch.isfinite(self.last_batch[2]).all():
            self.summarize_mels(*self.last_batch)
        weights = self.weights_path(epoch)
        if (args.save_every_weights or final) and not os.path.exists(weights):
            self.exporter.submit(
                state_dict=self.export_state_dict(),
                export_dtype=args.export_dtype,
                model_path=weights,
                **self.export_arguments(epoch),
            )

        suffix = LATEST_CHECKPOINT_SUFFIX if args.save_only_latest else self.global_step
        generator_extra = {
            "step": self.global_step,
            "epoch_step": self.epoch_step,
            "rng": rng,
        }
        if self.ema is not None:
            generator_extra["ema"] = self.ema.state_dict()
        if self.lr_schedule is not None:
            generator_extra["lr_schedule"] = self.lr_schedule
        paths = []
        for prefix, net, optimizer, scaler, extra in (
            ("D", self.net_d, self.optim_d, self.scaler_d, {"step": self.global_step}),
            ("G", self.net_g, self.optim_g, self.scaler_g, generator_extra),
        ):
            path = os.path.join(args.experiment_dir, f"{prefix}_{suffix}.pth")
            save_checkpoint(
                net,
                optimizer,
                optimizer.param_groups[0]["initial_lr"],
                epoch,
                f"{path}.tmp",
                scaler,
                extra,
            )
            paths.append(path)
        for path in paths:
            os.replace(f"{path}.tmp", path)
        if final:
            self.exporter.wait_for_completion()


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")
    main()
