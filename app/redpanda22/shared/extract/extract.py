import concurrent.futures
import glob
import json
import multiprocessing as mp
import os
import queue
import sys
import tempfile
import traceback

import numpy as np
import torch
import tqdm

now_dir = os.getcwd()
sys.path.append(os.path.join(now_dir))

# Zluda hijack
import shared.zluda
from shared.predictors.f0 import RVCRMVPE, Swift
from shared.predictors.swift_dependencies import ensure_swift_f0
from shared.utils import (
    ensure_embedding_files,
    extract_embedding_features_batch,
    get_embedding_metadata,
    load_audio_16k,
    load_embedding,
)
from shared.extract.preparing_files import generate_config, generate_filelist

CUDA_CHUNK_SIZE = 32
CPU_CHUNK_SIZE = 8
CUDA_MAX_RMVPE_FRAMES = 12288
CPU_MAX_RMVPE_FRAMES = 2048
CUDA_MAX_EMB_SAMPLES = 16000 * 64
CPU_MAX_EMB_SAMPLES = 16000 * 16
PM_CHUNK_SIZE = 16
MAX_PENDING_WRITES = 8


def readable_npy(path):
    if not os.path.isfile(path):
        return False
    try:
        np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception:
        return False
    return True


def save_npy(path, array):
    directory = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    handle, temporary = tempfile.mkstemp(dir=directory, prefix=".", suffix=".partial")
    try:
        with os.fdopen(handle, "wb") as file:
            np.save(file, array, allow_pickle=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


class FeatureInput:
    def __init__(self, f0_method="rmvpe", device="cpu"):
        self.hop_size = 160  # default
        self.sample_rate = 16000  # default
        self.f0_bin = 256
        self.f0_max = 1100.0
        self.f0_min = 50.0
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)
        self.device = device
        if f0_method == "rmvpe":
            self.model = RVCRMVPE(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method == "swift":
            self.model = Swift(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method != "pm":
            raise ValueError(f"Unsupported F0 method: {f0_method}")
        self.f0_method = f0_method

    def compute_f0(self, x, p_len=None):
        if self.f0_method == "pm":
            if p_len is None:
                p_len = x.shape[0] // self.hop_size
            f0 = self.get_pm(x, p_len)
        elif self.f0_method == "rmvpe":
            f0 = self.model.get_f0(x, filter_radius=0.03)
        elif self.f0_method == "swift":
            f0 = self.model.get_f0(
                x, p_len=p_len, f0_min=self.f0_min, f0_max=self.f0_max
            )
        return np.asarray(f0).copy()

    def compute_f0_batch(
        self, audios, max_batch_size=CUDA_CHUNK_SIZE, max_batch_frames=CUDA_MAX_RMVPE_FRAMES
    ):
        if not audios:
            return []
        if self.f0_method == "rmvpe":
            return [
                np.asarray(f0).copy()
                for f0 in self.model.get_f0_batch(
                    audios,
                    filter_radius=0.03,
                    max_batch_size=max_batch_size,
                    max_batch_frames=max_batch_frames,
                )
            ]
        return [self.compute_f0(audio) for audio in audios]

    def get_pm(self, x, p_len):
        import parselmouth

        f0 = (
            parselmouth.Sound(x, self.sample_rate)
            .to_pitch_ac(
                time_step=self.hop_size / self.sample_rate,
                voicing_threshold=0.6,
                pitch_floor=self.f0_min,
                pitch_ceiling=self.f0_max,
            )
            .selected_array["frequency"]
        )
        pad_size = (p_len - len(f0) + 1) // 2
        if pad_size > 0 or p_len - len(f0) - pad_size > 0:
            f0 = np.pad(
                f0, [[pad_size, p_len - len(f0) - pad_size]], mode="constant"
            )
        return f0

    def coarse_f0(self, f0):
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - self.f0_mel_min) * (
            self.f0_bin - 2
        ) / (self.f0_mel_max - self.f0_mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > self.f0_bin - 1] = self.f0_bin - 1
        f0_coarse = np.rint(f0_mel).astype(int)
        assert f0_coarse.max() <= 255 and f0_coarse.min() >= 1, (
            f0_coarse.max(),
            f0_coarse.min(),
        )
        return f0_coarse


def _build_lpt_chunks(items, chunk_size):
    """Sort work items by file size descending (LPT) and group into length-coherent chunks."""
    if not items:
        return []

    def _safe_size(item):
        try:
            return os.path.getsize(item[0])
        except OSError:
            return 0

    ordered = sorted(items, key=_safe_size, reverse=True)
    return [ordered[i : i + chunk_size] for i in range(0, len(ordered), chunk_size)]


def _save_f0_result(inp_path, opt_coarse, opt_full, feature_pit, f0_helper, device):
    try:
        if feature_pit.ndim != 1 or not feature_pit.size:
            raise ValueError("Pitch extraction returned an empty or invalid contour.")
        if not np.isfinite(feature_pit).all() or np.any(feature_pit < 0):
            raise ValueError("Pitch extraction returned invalid frequencies.")
        coarse_pit = f0_helper.coarse_f0(feature_pit)
        save_npy(opt_full, feature_pit)
        save_npy(opt_coarse, coarse_pit)
    except Exception as error:
        raise RuntimeError(
            f"An error occurred extracting file {inp_path} on {device}: {error}"
        ) from error


def _save_emb_result(inp_path, opt_emb, feats_out, expected_dim, device):
    try:
        if feats_out.ndim != 2 or feats_out.shape[1] != expected_dim:
            raise RuntimeError(
                f"{inp_path} produced shape {feats_out.shape}; expected "
                f"[frames, {expected_dim}]."
            )
        if not np.isfinite(feats_out).all():
            raise RuntimeError(f"{inp_path} produced non-finite values.")
        feats_fp16 = np.asarray(feats_out, dtype=np.float16)
        if not np.isfinite(feats_fp16).all():
            raise RuntimeError(f"{inp_path} overflowed float16 feature storage.")
        save_npy(opt_emb, feats_fp16)
    except Exception as error:
        raise RuntimeError(
            f"An error occurred extracting features for {inp_path} on {device}: {error}"
        ) from error


def _save_chunk_outputs(records, f0_helper, expected_dim, device):
    completed = 0
    for inp_path, opt_coarse, opt_full, opt_emb, f0_arr, emb_arr in records:
        if f0_arr is not None:
            _save_f0_result(inp_path, opt_coarse, opt_full, f0_arr, f0_helper, device)
            completed += 1
        if emb_arr is not None:
            _save_emb_result(inp_path, opt_emb, emb_arr, expected_dim, device)
            completed += 1
    return completed


def _drain_writes(pending_writes, progress_cb, max_inflight=0):
    while len(pending_writes) > max_inflight:
        future = pending_writes.pop(0)
        completed = future.result()
        if completed:
            progress_cb(completed)


def _process_device_chunks(
    next_chunk,
    device,
    f0_method,
    embedder_model,
    version,
    need_f0_any,
    need_emb_any,
    io_threads,
    progress_cb,
    stop_check,
):
    is_cuda = torch.device(device).type == "cuda"
    if is_cuda:
        torch.cuda.set_device(torch.device(device))

    f0_extractor = None
    if need_f0_any and f0_method is not None:
        f0_extractor = FeatureInput(f0_method=f0_method, device=device)

    embedder = None
    expected_dim = None
    if need_emb_any and embedder_model is not None:
        from transformers.utils import logging as transformers_logging

        transformers_logging.disable_progress_bar()
        transformers_logging.set_verbosity_error()
        embedder = load_embedding(embedder_model, version).to(device).float()
        embedder.eval()
        expected_dim = int(getattr(embedder, "feature_dim", 256 if version == "v1" else 768))

    max_batch = CUDA_CHUNK_SIZE if is_cuda else CPU_CHUNK_SIZE
    max_rmvpe_frames = CUDA_MAX_RMVPE_FRAMES if is_cuda else CPU_MAX_RMVPE_FRAMES
    max_emb_samples = CUDA_MAX_EMB_SAMPLES if is_cuda else CPU_MAX_EMB_SAMPLES

    loader_workers = max(2, min(6, io_threads))
    writer_workers = max(2, min(4, io_threads))

    def load_chunk(chunk):
        paths = [item[0] for item in chunk]
        audios = list(loader_pool.map(load_audio_16k, paths))
        return chunk, audios

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=loader_workers) as loader_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=writer_workers) as writer_pool,
    ):
        pending_writes = []

        def submit_next():
            if stop_check():
                return None
            chunk = next_chunk()
            if chunk is None:
                return None
            return prefetch_pool.submit(load_chunk, chunk)

        current_prefetch = submit_next()
        while current_prefetch is not None:
            if stop_check():
                break
            chunk, audios = current_prefetch.result()
            # Keep 1 chunk loading on CPU while this device computes the current chunk.
            current_prefetch = submit_next()

            f0_indices = [idx for idx, item in enumerate(chunk) if item[4]]
            emb_indices = [idx for idx, item in enumerate(chunk) if item[5]]

            f0_results = [None] * len(chunk)
            if f0_indices and f0_extractor is not None:
                f0_audios = [audios[idx] for idx in f0_indices]
                f0_batch = f0_extractor.compute_f0_batch(
                    f0_audios,
                    max_batch_size=max_batch,
                    max_batch_frames=max_rmvpe_frames,
                )
                for idx, f0_arr in zip(f0_indices, f0_batch):
                    f0_results[idx] = f0_arr

            emb_results = [None] * len(chunk)
            if emb_indices and embedder is not None:
                emb_audios = [audios[idx] for idx in emb_indices]
                emb_batch = extract_embedding_features_batch(
                    embedder,
                    emb_audios,
                    version,
                    device,
                    max_batch_size=max_batch,
                    max_batch_samples=max_emb_samples,
                )
                for idx, emb_arr in zip(emb_indices, emb_batch):
                    emb_results[idx] = emb_arr

            records = [
                (
                    item[0],
                    item[1],
                    item[2],
                    item[3],
                    f0_results[idx],
                    emb_results[idx],
                )
                for idx, item in enumerate(chunk)
            ]
            pending_writes.append(
                writer_pool.submit(
                    _save_chunk_outputs, records, f0_extractor, expected_dim, device
                )
            )
            _drain_writes(pending_writes, progress_cb, max_inflight=MAX_PENDING_WRITES)

        _drain_writes(pending_writes, progress_cb, max_inflight=0)


def _device_worker_process(
    work_queue,
    result_queue,
    stop_event,
    device,
    f0_method,
    embedder_model,
    version,
    need_f0_any,
    need_emb_any,
    io_threads,
):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    torch.set_num_threads(max(1, min(2, io_threads)))

    def next_chunk():
        while not stop_event.is_set():
            try:
                return work_queue.get(timeout=0.5)
            except queue.Empty:
                continue
        return None

    try:
        _process_device_chunks(
            next_chunk=next_chunk,
            device=device,
            f0_method=f0_method,
            embedder_model=embedder_model,
            version=version,
            need_f0_any=need_f0_any,
            need_emb_any=need_emb_any,
            io_threads=io_threads,
            progress_cb=lambda n: result_queue.put(("progress", n)),
            stop_check=stop_event.is_set,
        )
        result_queue.put(("done", device))
    except BaseException as error:
        stop_event.set()
        detail = f"{error}\n{traceback.format_exc()}"
        try:
            result_queue.put(("error", detail))
            result_queue.close()
            result_queue.join_thread()
        except Exception:
            pass
        sys.exit(1)


def _pm_worker_process(work_queue, result_queue, stop_event):
    fe = FeatureInput(f0_method="pm", device="cpu")
    try:
        while not stop_event.is_set():
            try:
                chunk = work_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if chunk is None:
                break
            completed = 0
            for inp_path, opt_coarse, opt_full, _, _, _ in chunk:
                if stop_event.is_set():
                    break
                audio = load_audio_16k(inp_path)
                feature_pit = fe.compute_f0(audio)
                _save_f0_result(inp_path, opt_coarse, opt_full, feature_pit, fe, "cpu")
                completed += 1
            if completed:
                result_queue.put(("progress", completed))
        result_queue.put(("done", "cpu"))
    except BaseException as error:
        stop_event.set()
        detail = f"{error}\n{traceback.format_exc()}"
        try:
            result_queue.put(("error", detail))
            result_queue.close()
            result_queue.join_thread()
        except Exception:
            pass
        sys.exit(1)


def _run_multiprocess_queue(chunks, worker_specs, progress):
    if not chunks or not worker_specs:
        return
    ctx = mp.get_context("spawn")
    work_queue = ctx.Queue()
    result_queue = ctx.Queue()
    stop_event = ctx.Event()
    for chunk in chunks:
        work_queue.put(chunk)
    for _ in worker_specs:
        work_queue.put(None)

    processes = []
    thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    saved_env = {var: os.environ.get(var) for var in thread_vars}
    try:
        for var in thread_vars:
            os.environ.setdefault(var, "1")
        try:
            for target, extra_args in worker_specs:
                proc = ctx.Process(
                    target=target,
                    args=(work_queue, result_queue, stop_event, *extra_args),
                )
                proc.start()
                processes.append(proc)
        finally:
            for var, prev in saved_env.items():
                if prev is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = prev

        finished = 0
        total_workers = len(processes)
        error_message = None

        while finished < total_workers:
            try:
                kind, payload = result_queue.get(timeout=0.2)
            except queue.Empty:
                dead_error = [
                    proc for proc in processes if not proc.is_alive() and proc.exitcode not in (0, None)
                ]
                if dead_error:
                    stop_event.set()
                    error_message = (
                        f"Extraction worker exited unexpectedly with code {dead_error[0].exitcode}."
                    )
                    break
                if all(not proc.is_alive() for proc in processes):
                    break
                continue

            if kind == "progress":
                progress.update(payload)
            elif kind == "done":
                finished += 1
            elif kind == "error":
                stop_event.set()
                error_message = payload
                break

        # Drain any remaining progress updates before joining.
        while True:
            try:
                kind, payload = result_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                progress.update(payload)
            elif kind == "error" and error_message is None:
                error_message = payload

        if error_message is not None:
            stop_event.set()
            for proc in processes:
                if proc.is_alive():
                    proc.terminate()
            for proc in processes:
                proc.join(timeout=5)
            raise RuntimeError(error_message)

        for proc in processes:
            proc.join()
            if proc.exitcode not in (0, None):
                raise RuntimeError(
                    f"Extraction worker exited unexpectedly with code {proc.exitcode}."
                )
    except KeyboardInterrupt:
        stop_event.set()
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        for proc in processes:
            proc.join(timeout=5)
        raise
    finally:
        for q in (work_queue, result_queue):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass


def _run_device_pool(
    items,
    devices,
    f0_method,
    embedder_model,
    version,
    threads,
    progress,
    need_f0_any,
    need_emb_any,
):
    if not items:
        return
    if not devices:
        raise ValueError("No extraction devices were selected.")

    is_cuda_pool = all(torch.device(d).type == "cuda" for d in devices)
    chunk_size = CUDA_CHUNK_SIZE if is_cuda_pool else CPU_CHUNK_SIZE
    chunks = _build_lpt_chunks(items, chunk_size)
    active_devices = devices[: len(chunks)]
    threads_per_device = max(2, int(threads) // max(1, len(active_devices)))

    if len(active_devices) == 1:
        chunk_iter = iter(chunks)
        _process_device_chunks(
            next_chunk=lambda: next(chunk_iter, None),
            device=active_devices[0],
            f0_method=f0_method,
            embedder_model=embedder_model,
            version=version,
            need_f0_any=need_f0_any,
            need_emb_any=need_emb_any,
            io_threads=threads_per_device,
            progress_cb=progress.update,
            stop_check=lambda: False,
        )
        return

    worker_specs = [
        (
            _device_worker_process,
            (
                device,
                f0_method,
                embedder_model,
                version,
                need_f0_any,
                need_emb_any,
                threads_per_device,
            ),
        )
        for device in active_devices
    ]
    _run_multiprocess_queue(chunks, worker_specs, progress)


def run_unified_extraction(
    files,
    devices,
    f0_method,
    embedder_model,
    version,
    threads,
    progress,
    force_pitch=False,
):
    if not files:
        return
    if not devices:
        raise ValueError("No extraction devices were selected.")
    if f0_method == "swift" and (
        not torch.cuda.is_available()
        or any(torch.device(device).type != "cuda" for device in devices)
    ):
        raise RuntimeError(
            "SwiftF0 training extraction requires a CUDA GPU. Select a GPU or use RMVPE."
        )

    threads = max(1, int(threads))
    work_items = []
    skipped_units = 0
    for inp_path, opt_coarse, opt_full, opt_emb in files:
        need_f0 = force_pitch or not (readable_npy(opt_coarse) and readable_npy(opt_full))
        need_emb = not readable_npy(opt_emb)
        if not need_f0:
            skipped_units += 1
        if not need_emb:
            skipped_units += 1
        if need_f0 or need_emb:
            work_items.append((inp_path, opt_coarse, opt_full, opt_emb, need_f0, need_emb))

    if skipped_units:
        progress.update(skipped_units)
    if not work_items:
        return

    need_f0_any = any(item[4] for item in work_items)
    need_emb_any = any(item[5] for item in work_items)

    # Pre-download/verify shared model files on the main process before spawning workers.
    if need_f0_any and f0_method == "swift":
        ensure_swift_f0()
    if need_emb_any:
        ensure_embedding_files(embedder_model, version)

    if f0_method == "pm":
        if need_f0_any:
            pm_items = [item for item in work_items if item[4]]
            progress.set_description("Extracting F0 (pm)")
            pm_chunks = _build_lpt_chunks(pm_items, PM_CHUNK_SIZE)
            worker_count = min(threads, len(pm_chunks))
            if worker_count == 1:
                fe = FeatureInput(f0_method="pm", device="cpu")
                for chunk in pm_chunks:
                    for inp_path, opt_coarse, opt_full, _, _, _ in chunk:
                        audio = load_audio_16k(inp_path)
                        feature_pit = fe.compute_f0(audio)
                        _save_f0_result(
                            inp_path, opt_coarse, opt_full, feature_pit, fe, "cpu"
                        )
                    progress.update(len(chunk))
            else:
                _run_multiprocess_queue(
                    pm_chunks, [(_pm_worker_process, ())] * worker_count, progress
                )

        if need_emb_any:
            emb_items = [
                (item[0], item[1], item[2], item[3], False, True)
                for item in work_items
                if item[5]
            ]
            progress.set_description(f"Extracting features ({embedder_model})")
            _run_device_pool(
                emb_items,
                devices,
                f0_method=None,
                embedder_model=embedder_model,
                version=version,
                threads=threads,
                progress=progress,
                need_f0_any=False,
                need_emb_any=True,
            )
        return

    if need_f0_any and need_emb_any:
        progress.set_description(f"Extracting F0 ({f0_method}) + {embedder_model}")
    elif need_f0_any:
        progress.set_description(f"Extracting F0 ({f0_method})")
    else:
        progress.set_description(f"Extracting features ({embedder_model})")

    _run_device_pool(
        work_items,
        devices,
        f0_method=f0_method if need_f0_any else None,
        embedder_model=embedder_model if need_emb_any else None,
        version=version,
        threads=threads,
        progress=progress,
        need_f0_any=need_f0_any,
        need_emb_any=need_emb_any,
    )


if __name__ == "__main__":
    exp_dir = sys.argv[1]
    f0_method = sys.argv[2]
    num_processes = int(sys.argv[3])
    gpus = sys.argv[4]
    sample_rate = sys.argv[5]
    embedder_model = sys.argv[6]
    include_mutes = 0
    version = sys.argv[8] if len(sys.argv) > 8 else "v2"

    wav_path = os.path.join(exp_dir, "sliced_audios")

    if not os.path.exists(wav_path):
        print(
            f"Folder for feature extraction not found at {wav_path}. Did you run the preprocessing step?"
        )
        sys.exit(1)

    os.makedirs(os.path.join(exp_dir, "f0"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "f0_voiced"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "extracted"), exist_ok=True)

    metadata = get_embedding_metadata(embedder_model, version)
    file_path = os.path.join(exp_dir, "model_info.json")
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}
    dataset_format = str(data.get("dataset_format", "wav")).strip().lower()
    if dataset_format not in {"wav", "flac"}:
        dataset_format = "wav"
    previous_embedder = data.get("embedder_model")
    previous_version = data.get("version")
    previous_dim = data.get("feature_dim")
    previous_output = data.get("feature_output")
    previous_fingerprint = data.get("feature_fingerprint")
    feature_contract_changed = previous_embedder is not None and (
        previous_embedder != metadata["embedder_model"]
        or (
            previous_version is not None
            and previous_version != metadata["version"]
        )
        or (previous_dim is not None and int(previous_dim) != metadata["feature_dim"])
        or (
            previous_output is not None
            and previous_output != metadata["feature_output"]
        )
        or (
            previous_fingerprint is not None
            and previous_fingerprint != metadata["feature_fingerprint"]
        )
    )
    for stale_path in glob.glob(os.path.join(exp_dir, ".*.partial")):
        os.remove(stale_path)
    if not feature_contract_changed:
        unreadable = 0
        for existing_feature_path in glob.glob(
            os.path.join(exp_dir, "extracted", "*.npy")
        ):
            try:
                existing_shape = np.load(
                    existing_feature_path, mmap_mode="r", allow_pickle=False
                ).shape
            except Exception:
                os.remove(existing_feature_path)
                unreadable += 1
                continue
            if len(existing_shape) != 2 or existing_shape[1] != metadata["feature_dim"]:
                feature_contract_changed = True
                break
        if unreadable:
            print(f"Removed {unreadable} unreadable feature file(s); they are extracted again.")
    if feature_contract_changed:
        generator_checkpoints = glob.glob(os.path.join(exp_dir, "G_*.pth"))
        if generator_checkpoints:
            raise RuntimeError(
                "This experiment already has resumable generator checkpoints for a "
                "different embedder. Use a new model name or remove those checkpoints "
                "before changing the embedder."
            )
        for stale_path in glob.glob(os.path.join(exp_dir, "extracted", "*.npy")):
            os.remove(stale_path)
        for stale_path in glob.glob(os.path.join(exp_dir, "*.index")):
            os.remove(stale_path)
        print("Embedder changed; removed stale features and indexes.")

    f0_model = "rmvpe_rvc" if f0_method == "rmvpe" else f0_method
    force_pitch_extraction = (
        data.get("f0_method") != f0_method
        or data.get("f0_model", data.get("f0_method")) != f0_model
    )
    if force_pitch_extraction:
        for folder in ("f0", "f0_voiced"):
            for stale_path in glob.glob(os.path.join(exp_dir, folder, "*.npy")):
                os.remove(stale_path)
    data.update(metadata)
    data["f0_method"] = f0_method
    data["f0_model"] = f0_model
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

    files = []
    audio_extension = f".{dataset_format}"
    for file in sorted(glob.glob(os.path.join(wav_path, f"*{audio_extension}"))):
        file_name = os.path.basename(file)
        feature_name = (
            file_name.replace("wav", "npy")
            if dataset_format == "wav"
            else f"{file_name}.npy"
        )
        file_info = [
            file,
            os.path.join(exp_dir, "f0", file_name + ".npy"),
            os.path.join(exp_dir, "f0_voiced", file_name + ".npy"),
            os.path.join(exp_dir, "extracted", feature_name),
        ]
        files.append(file_info)

    if not files:
        print(
            f"Sliced audios not found at {wav_path}. Did you run the preprocessing step?"
        )
        sys.exit(1)

    devices = ["cpu"] if gpus == "-" else [f"cuda:{idx}" for idx in gpus.split("-")]

    with tqdm.tqdm(
        total=2 * len(files),
        desc=f"Extracting F0 ({f0_method}) + {embedder_model}",
        unit="task",
        dynamic_ncols=True,
    ) as progress:
        run_unified_extraction(
            files,
            devices,
            f0_method,
            embedder_model,
            version,
            num_processes,
            progress,
            force_pitch=False,
        )

    generate_config(sample_rate, exp_dir, version)
    generate_filelist(exp_dir, sample_rate, include_mutes)
