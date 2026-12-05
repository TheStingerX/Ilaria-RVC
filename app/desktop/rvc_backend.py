"""Thread-safe backend bridge wrapping Ilaria-RVC modules without Gradio."""
from __future__ import annotations

import ast
from contextlib import contextmanager
from datetime import datetime
import functools
import inspect
from io import BytesIO
import json
import logging
import os
from pathlib import Path
from random import shuffle
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import uuid

DESKTOP_ROOT = Path(__file__).resolve().parent
APP_ROOT = DESKTOP_ROOT.parent
PROJECT_ROOT = APP_ROOT.parent

CPU_THREADS = 8
MAX_CPU_THREADS = 12
RESTART_FOR_UPDATE = 42
RESTART_UI = 43
SR_DICT = {
    "32k": 32000,
    "40k": 40000,
    "48k": 48000,
    "44.1k": 44100,
}
AUTO_INFERENCE_EMBEDDER = "Auto (model default)"
LOGGER = logging.getLogger("ilaria.desktop.backend")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ORIGINAL_POPEN = subprocess.Popen


def resolve_python_executable(app_root: Path = APP_ROOT) -> str:
    """Resolve console python.exe for worker subprocesses (never pythonw.exe)."""
    upgraded = app_root / "runtime-py310"
    upgraded_py = upgraded / "Scripts" / "python.exe"
    if upgraded_py.is_file() and (upgraded / ".cuda-verified").is_file():
        return str(upgraded_py)

    cur_dir_py = Path(sys.executable).with_name("python.exe")
    if cur_dir_py.is_file():
        return str(cur_dir_py)

    bundled = app_root / "runtime" / "python.exe"
    if bundled.is_file():
        return str(bundled)

    return sys.executable or "python"


class OperationGate:
    """Tracks active operations and spawned subprocesses safely across threads."""

    def __init__(self):
        self.lock = threading.RLock()
        self.active: dict[str, int] = {}
        self.children: list[subprocess.Popen] = []
        self.updating = False

    def enter(self, label: str) -> None:
        with self.lock:
            if self.updating:
                raise RuntimeError("An update is being prepared. Wait for Ilaria RVC to restart.")
            self.active[label] = self.active.get(label, 0) + 1

    def leave(self, label: str) -> None:
        with self.lock:
            count = self.active.get(label, 0)
            if count <= 1:
                self.active.pop(label, None)
            else:
                self.active[label] = count - 1

    def track(self, function, label: str):
        if inspect.isgeneratorfunction(function):
            @functools.wraps(function)
            def generator(*args, **kwargs):
                self.enter(label)
                try:
                    yield from function(*args, **kwargs)
                finally:
                    self.leave(label)

            return generator

        @functools.wraps(function)
        def synchronous(*args, **kwargs):
            self.enter(label)
            try:
                return function(*args, **kwargs)
            finally:
                self.leave(label)

        return synchronous

    def process(self, *args, **kwargs):
        with self.lock:
            if self.updating:
                raise RuntimeError("An update is being prepared. New processes cannot start yet.")
            if os.name == "nt" and "creationflags" not in kwargs:
                kwargs["creationflags"] = _NO_WINDOW
            child = _ORIGINAL_POPEN(*args, **kwargs)
            self.children.append(child)
            return child

    def prune_children(self) -> None:
        with self.lock:
            self.children = [c for c in self.children if c.poll() is None]

    def is_busy(self) -> bool:
        with self.lock:
            self.prune_children()
            return self.updating or bool(self.active) or bool(self.children)

    def active_labels(self) -> list[str]:
        with self.lock:
            return sorted(self.active.keys())

    def begin_update(self, ignored_operations=()) -> None:
        with self.lock:
            self.prune_children()
            if self.updating:
                raise RuntimeError("An update is already being prepared.")
            blocking = self.active.keys() - set(ignored_operations)
            if blocking or self.children:
                labels = ", ".join(sorted(blocking)) or "a background process"
                raise RuntimeError("Wait for the current operation to finish: " + labels + ".")
            self.updating = True

    def cancel_update(self) -> None:
        with self.lock:
            self.updating = False

    def terminate_children(self) -> None:
        with self.lock:
            self.prune_children()
            for child in list(self.children):
                try:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=_NO_WINDOW,
                            timeout=4,
                        )
                    else:
                        child.terminate()
                except Exception:
                    pass
            self.children.clear()


def load_glossary() -> tuple[str, list[tuple[str, str]]]:
    """Extract TUTORIAL_INTRO and TUTORIAL_SECTIONS safely from ILARIA_RVC.py via AST."""
    src_path = APP_ROOT / "ILARIA_RVC.py"
    if not src_path.is_file():
        return "# ILARIA RVC Glossary", []

    source = src_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(src_path))
    intro = ""
    sections: list[tuple[str, str]] = []

    def _eval_str_expr(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, (ast.Tuple, ast.List)):
            out = []
            for elt in node.elts:
                val = _eval_str_expr(elt)
                if val is not None:
                    out.append(val)
            return tuple(out) if isinstance(node, ast.Tuple) else out
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = _eval_str_expr(node.left)
            right = _eval_str_expr(node.right)
            if isinstance(left, str) and isinstance(right, str):
                return left + right
            if isinstance(left, tuple) and isinstance(right, tuple):
                return left + right
        return None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    if target.id == "TUTORIAL_INTRO":
                        val = _eval_str_expr(stmt.value)
                        if isinstance(val, str):
                            intro = val
                    elif target.id == "TUTORIAL_SECTIONS":
                        val = _eval_str_expr(stmt.value)
                        if isinstance(val, tuple):
                            for item in val:
                                if isinstance(item, tuple) and len(item) == 2:
                                    sections.append((str(item[0]), str(item[1])))
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == "TUTORIAL_SECTIONS" and isinstance(stmt.op, ast.Add):
                val = _eval_str_expr(stmt.value)
                if isinstance(val, tuple):
                    for item in val:
                        if isinstance(item, tuple) and len(item) == 2:
                            sections.append((str(item[0]), str(item[1])))

    cleaned: list[tuple[str, str]] = []
    for idx, (title, body) in enumerate(sections, 1):
        prefix, _, rest = title.partition(". ")
        clean_title = f"{idx}. {rest}" if prefix.isdecimal() and rest else f"{idx}. {title}"
        cleaned.append((clean_title, body))
    return intro, cleaned


def _fig_to_png_bytes(figure) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(figure)
    buf = BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()


_EDGE_TRANSIENT_MARKERS = (
    "NoAudioReceived",
    "ClientResponseError",
    "WSServerHandshakeError",
    "ClientConnectorError",
    "TimeoutError",
    "ServerDisconnectedError",
    "ConnectionResetError",
    "403",
    "500",
    "502",
    "503",
    "504",
)


def _build_resilient_edge_caller(py_exe: str, ilaria_tts_module, *, sleep_fn=time.sleep):
    """Build an Edge TTS runner that invokes console python.exe and retries transient/prosody drops."""
    worker_script = str(Path(ilaria_tts_module.__file__).resolve())

    def _patched_edge(request: dict, timeout: float):
        op = request.get("operation", "synthesize")
        voice = str(request.get("voice") or "")
        if op == "synthesize":
            txt = str(request.get("text") or "").strip()
            if not any(ch.isalnum() or ord(ch) > 127 for ch in txt):
                raise ValueError("Enter speakable text (letters or numbers) before generating speech.")

        pitch = str(request.get("pitch") or "+0Hz")
        rate = str(request.get("rate") or "+0%")
        volume = str(request.get("volume") or "+0%")

        attempts: list[tuple[dict, float, str, bool]] = [
            (dict(request), 0.0, "", False),
            (dict(request), 0.7, "", False),
        ]
        if op == "synthesize":
            if pitch not in ("", "+0Hz", "0Hz"):
                req_no_pitch = dict(request)
                req_no_pitch["pitch"] = "+0Hz"
                attempts.append(
                    (
                        req_no_pitch,
                        0.4,
                        f"Voice {voice} rejected source pitch {pitch}; synthesized with +0Hz.",
                        True,
                    )
                )
            if rate not in ("", "+0%", "0%") or volume not in ("", "+0%", "0%"):
                req_neutral = dict(request)
                req_neutral["rate"] = "+0%"
                req_neutral["volume"] = "+0%"
                req_neutral["pitch"] = "+0Hz"
                attempts.append(
                    (
                        req_neutral,
                        0.4,
                        f"Voice {voice} rejected prosody overrides; synthesized with default settings.",
                        True,
                    )
                )

        deadline = time.monotonic() + float(timeout)
        last_detail = ""
        for idx, (attempt_req, backoff, fallback_note, requires_no_audio) in enumerate(attempts):
            if idx > 0 and requires_no_audio and "NoAudioReceived" not in last_detail:
                break
            if backoff > 0:
                delay = min(backoff, max(0.0, deadline - time.monotonic()))
                if delay > 0:
                    sleep_fn(delay)

            remaining = max(5.0, deadline - time.monotonic())
            result = ilaria_tts_module._run(
                [py_exe, "-X", "utf8", worker_script, "--edge-worker"],
                remaining,
                json.dumps(attempt_req),
            )
            if result.returncode == 0:
                if fallback_note:
                    LOGGER.warning(fallback_note)
                return json.loads(result.stdout)

            last_detail = (result.stdout or result.stderr or "").strip()[:320]
            if not any(tok in last_detail for tok in _EDGE_TRANSIENT_MARKERS):
                break

        LOGGER.warning(
            "Edge TTS failed (voice=%s, rate=%s, volume=%s, pitch=%s, chars=%d): %s",
            voice,
            rate,
            volume,
            pitch,
            len(str(request.get("text") or "")),
            last_detail,
        )
        if "NoAudioReceived" in last_detail:
            raise RuntimeError(
                "Edge TTS returned no audio for this voice/text (NoAudioReceived). "
                "Try again, choose a voice matching the text language, set Source Pitch to 0 Hz, "
                "or use Windows/Kokoro offline voices."
            )
        raise RuntimeError(
            "Edge TTS could not connect or complete the request. "
            "Check your connection or try Windows voices. " + last_detail
        )

    return _patched_edge


class RVCBackend:
    """Stateful wrapper around Ilaria-RVC inference, TTS, training, and model tools."""

    def __init__(self):
        self.app_root = APP_ROOT
        self.project_root = PROJECT_ROOT
        self.now_dir = str(APP_ROOT)
        self.python_executable = resolve_python_executable(APP_ROOT)
        self.gate = OperationGate()
        self.voice_lock = threading.RLock()

        self.initialized = False
        self.config = None
        self.vc = None
        self.loaded_voice: str | None = None
        self.voice_selection_started = False
        self.training_session = None
        self.training_queue = None
        self.tensorboard_server = None
        self.gpus = ""
        self.gpu_infos: list[str] = []
        self.gpu_info_text = ""
        self.startup_training_devices: list = []
        self.startup_training_precisions: list[str] = ["FP32"]
        self.startup_training_precision = "FP32"
        self.manual_training_precision: str | None = None
        self.precision_preference_path = APP_ROOT / ".ilaria-settings" / "training-precision"
        self.f0_gpu_visible = True
        self.version = "3.0.0"
        self.weight_root = ""
        self.index_root = ""
        self.temp_dir = APP_ROOT / "TEMP"
        self._startup_summary: dict = {}

    def ensure_paths(self) -> None:
        ilaria_dir = str(self.app_root / "ilaria")
        root_str = str(self.app_root)
        if ilaria_dir not in sys.path:
            sys.path.insert(0, ilaria_dir)
        if root_str not in sys.path:
            sys.path.append(root_str)

    def initialize(self, *, preload_rmvpe_model: bool = True) -> dict:
        if self.initialized:
            return dict(self._startup_summary)

        self.ensure_paths()
        os.chdir(self.now_dir)
        os.environ["USE_LIBUV"] = "0"
        os.environ.setdefault("rmvpe_root", str(self.app_root / "assets" / "rmvpe"))

        from dotenv import load_dotenv
        load_dotenv()

        import matplotlib
        matplotlib.use("Agg")

        shutil.rmtree(self.temp_dir, ignore_errors=True)
        shutil.rmtree(self.app_root / "runtime" / "Lib" / "site-packages" / "infer_pack", ignore_errors=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        (self.app_root / "logs").mkdir(parents=True, exist_ok=True)
        os.environ["TEMP"] = str(self.temp_dir)

        from ilaria_model_paths import models_root
        models_root(self.now_dir).mkdir(exist_ok=True)
        self.weight_root = self.index_root = str(models_root(self.now_dir))
        os.environ["weight_root"] = self.weight_root
        os.environ["index_root"] = self.index_root

        import torch
        torch.manual_seed(114514)

        from configs.config import Config
        from infer.modules.vc.modules import VC
        from ilaria_inference_pipeline import preload_rmvpe
        from ilaria_training_dashboard import LocalTensorBoard
        from ilaria_training_precision import (
            PRECISIONS,
            automatic_precision,
            available_precisions,
            describe_cuda,
            precision_preference,
        )
        from ilaria_training_queue import TrainingQueue
        from ilaria_training_tools import TrainingSession
        from ilaria_updater import read_local_version
        import ilaria_tts

        # Patch Edge TTS worker to always invoke console python.exe with retry & prosody fallback
        ilaria_tts._edge = _build_resilient_edge_caller(self.python_executable, ilaria_tts)

        saved_argv = list(sys.argv)
        try:
            sys.argv = ["IlariaRVC", "--pycmd", self.python_executable, "--noautoopen"]
            self.config = Config()
        finally:
            sys.argv = saved_argv

        self.config.n_cpu = CPU_THREADS
        self.vc = VC(self.config)
        self.f0_gpu_visible = self.config.dml is False

        if self.config.dml:
            import fairseq

            def forward_dml(ctx, x, scale):
                ctx.scale = scale
                return x.clone().detach()

            fairseq.modules.grad_multiply.GradMultiply.forward = forward_dml

        try:
            self.version = str(read_local_version(self.now_dir))
        except Exception:
            self.version = "3.0.0"

        ngpu = torch.cuda.device_count()
        self.gpu_infos = []
        if_gpu_ok = False
        if torch.cuda.is_available() or ngpu != 0:
            for i in range(ngpu):
                gname = torch.cuda.get_device_name(i)
                if any(
                    tok in gname.upper()
                    for tok in (
                        "10", "16", "20", "30", "40", "50", "A2", "A3", "A4", "P4",
                        "A50", "500", "A60", "70", "80", "90", "M4", "T4", "TITAN",
                    )
                ):
                    if_gpu_ok = True
                    self.gpu_infos.append(f"{i}\t{gname}")
        self.gpu_info_text = "\n".join(self.gpu_infos) if (if_gpu_ok and self.gpu_infos) else "Your GPU doesn't work for training"
        self.gpus = "-".join([line[0] for line in self.gpu_infos])

        self.manual_training_precision = precision_preference(self.precision_preference_path)
        notebook_prec = os.environ.get("ILARIA_TRAIN_PRECISION")
        notebook_train = notebook_prec == "Auto"
        if self.manual_training_precision is None and notebook_prec in PRECISIONS:
            self.manual_training_precision = notebook_prec

        self.startup_training_devices = describe_cuda(torch.cuda, self.gpus)
        self.startup_training_precisions = available_precisions(self.startup_training_devices)
        self.startup_training_precision = (
            self.manual_training_precision
            if self.manual_training_precision in self.startup_training_precisions
            else automatic_precision(self.startup_training_devices, notebook_train)
        )

        self.training_session = TrainingSession(self.now_dir)
        self.training_queue = TrainingQueue(self.now_dir, self.run_queued_training, self.gate)
        self.tensorboard_server = LocalTensorBoard(self.now_dir)

        if preload_rmvpe_model:
            threading.Thread(target=preload_rmvpe, args=(self.config,), name="RMVPE startup", daemon=True).start()

        gpu_mem_gib = 0.0
        if str(self.config.device).startswith("cuda") and torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(torch.device(self.config.device))
                gpu_mem_gib = props.total_memory / (1024 ** 3)
            except Exception:
                pass

        models, indexes = self.list_models_and_indexes()
        self._startup_summary = {
            "version": self.version,
            "device": str(self.config.device),
            "gpu_name": str(self.config.gpu_name or "CPU / DirectML"),
            "gpu_mem_gib": gpu_mem_gib,
            "gpu_info": self.gpu_info_text,
            "gpus": self.gpus,
            "cuda_available": bool(self.startup_training_devices),
            "bf16_supported": "BF16" in self.startup_training_precisions,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda or "CPU"),
            "precisions": list(self.startup_training_precisions),
            "precision": self.startup_training_precision,
            "precision_manual": self.manual_training_precision is not None,
            "is_dml": bool(self.config.dml),
            "f0_gpu_visible": bool(self.f0_gpu_visible),
            "models": models,
            "indexes": indexes,
            "datasets": self.list_datasets(),
            "experiments": self.list_experiments(),
        }
        self.initialized = True
        return dict(self._startup_summary)

    def warm_default_voice(self) -> None:
        if not self.initialized or self.config.dml or not str(self.config.device).startswith("cuda"):
            return
        models, _ = self.list_models_and_indexes()
        if not models:
            return
        default_voice = min(models, key=str.casefold)
        try:
            import numpy as np
            import torch
            from ilaria_hubert_assets import inference_embedder_installed
            from ilaria_inference_pipeline import change_rms

            with self.gate.lock:
                if self.gate.updating or any(c.poll() is None for c in self.gate.children):
                    return
                self.gate.enter("inference warmup")
            try:
                with self.voice_lock:
                    if self.voice_selection_started and self.loaded_voice != default_voice:
                        return
                    free_vram, _ = torch.cuda.mem_get_info(self.config.device)
                    if free_vram < 3 * 1024 ** 3:
                        return
                    if self.loaded_voice != default_voice:
                        self.vc.get_vc(default_voice, find_index=False, reuse_loaded=True)
                        self.loaded_voice = default_voice
                    embedder = self.vc.cpt.get("embedder_model") or "contentvec"
                    if not inference_embedder_installed(self.now_dir, embedder):
                        return
                    self.vc.ensure_embedder_loaded()
                silence = np.zeros(16000, dtype=np.float32)
                change_rms(silence, 16000, silence, 16000, 0.25)
            finally:
                self.gate.leave("inference warmup")
        except Exception:
            LOGGER.debug("Default voice warmup skipped", exc_info=True)

    # ------------------------------------------------------------------
    # Discovery helpers
    # ------------------------------------------------------------------
    def list_models_and_indexes(self) -> tuple[list[str], list[str]]:
        self.ensure_paths()
        from ilaria_model_paths import models_root, voice_files

        w_root = self.weight_root or str(models_root(self.now_dir))
        i_root = self.index_root or w_root
        models = sorted(voice_files(w_root), key=str.casefold)
        indexes = sorted(
            (
                path.as_posix()
                for path in Path(i_root).rglob("*")
                if path.is_file()
                and path.suffix.casefold() == ".index"
                and not path.name.casefold().startswith("trained_")
            ),
            key=str.casefold,
        )
        return models, indexes

    def list_experiments(self) -> list[str]:
        logs_dir = self.app_root / "logs"
        if not logs_dir.is_dir():
            return []
        excluded = {"mute", "mute_spin-v2"}
        return sorted(
            (p.name for p in logs_dir.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name not in excluded),
            key=str.casefold,
        )

    def list_datasets(self) -> list[str]:
        self.ensure_paths()
        from ilaria_dataset_upload import list_datasets
        return list_datasets(self.now_dir)

    def pitch_methods_inference(self) -> list[str]:
        if self.config and self.config.dml:
            return ["pm", "harvest", "rmvpe", "fcpe"]
        return ["rmvpe", "swift", "beatrice", "fcpe", "parselmouth", "harvest", "crepe"]

    def pitch_methods_training(self) -> list[str]:
        methods = ["rmvpe", "swift", "beatrice", "fcpe", "parselmouth", "harvest", "dio"]
        if self.startup_training_devices and self.f0_gpu_visible:
            methods.append("rmvpe_gpu")
        return methods

    def custom_embedder_names(self) -> list[str]:
        self.ensure_paths()
        from ilaria_embedders import custom_embedder_names
        return list(custom_embedder_names(self.now_dir))

    def inference_embedder_choices(self) -> list[str]:
        self.ensure_paths()
        from ilaria_embedders import INFERENCE_EMBEDDERS
        return [AUTO_INFERENCE_EMBEDDER, *INFERENCE_EMBEDDERS, "custom"]

    def post_effects_choices(self) -> list[str]:
        self.ensure_paths()
        from ilaria_inference_effects import POST_EFFECTS
        return list(POST_EFFECTS)

    # ------------------------------------------------------------------
    # Voice Loading & Inference
    # ------------------------------------------------------------------
    def select_voice(self, sid: str | None) -> dict:
        self.ensure_paths()
        sid = (sid or "").strip()
        from ilaria_inference_pipeline import release_rmvpe
        from ilaria_model_paths import voice_path
        from ilaria_pitch import release_fcpe
        from ilaria_vocoder import checkpoint_vocoder

        models, indexes = self.list_models_and_indexes()
        if not sid:
            with self.voice_lock:
                self.voice_selection_started = True
                self.loaded_voice = None
                release_rmvpe()
                release_fcpe()
                if self.vc is not None:
                    self.vc.get_vc("", 0.33, 0.33, find_index=False, reuse_loaded=True)
            return {
                "sid": "",
                "loaded": False,
                "n_spk": 1,
                "max_spk": 0,
                "if_f0": 1,
                "tgt_sr": 0,
                "version": "",
                "vocoder": "",
                "embedder_model": "",
                "matched_index": "",
                "models": models,
                "indexes": indexes,
                "error": "",
            }

        self.gate.enter("model loading")
        try:
            with self.voice_lock:
                self.voice_selection_started = True
                self.loaded_voice = None
                self.vc.get_vc(sid, 0.33, 0.33, find_index=False, reuse_loaded=True)
                self.loaded_voice = sid

                cpt = self.vc.cpt or {}
                n_spk = int(cpt.get("config", [0, 0, 1])[-3]) if cpt.get("config") else 1
                if_f0 = int(self.vc.if_f0 or 0)
                tgt_sr = int(self.vc.tgt_sr or 0)
                version = str(self.vc.version or "v1")
                vocoder = checkpoint_vocoder(cpt)
                embedder_model = str(cpt.get("embedder_model") or "contentvec")
        except Exception as exc:
            return {
                "sid": sid,
                "loaded": False,
                "n_spk": 1,
                "max_spk": 0,
                "if_f0": 1,
                "tgt_sr": 0,
                "version": "",
                "vocoder": "",
                "embedder_model": "",
                "matched_index": "",
                "models": models,
                "indexes": indexes,
                "error": str(exc),
            }
        finally:
            self.gate.leave("model loading")

        model_stem = Path(sid.replace("\\", "/")).stem.casefold()
        matches = []
        if model_stem:
            group = voice_path(self.weight_root, sid).parent.name.casefold()
            for path in indexes:
                parts = path.replace("\\", "/").casefold().split("/")
                idx_stem = Path(parts[-1]).stem
                if group in parts[1:-1]:
                    matches.append((0, path))
                elif idx_stem == model_stem:
                    matches.append((1, path))
                elif "_" + model_stem + "_" in "_" + idx_stem + "_":
                    matches.append((2, path))
        matched = min(matches, key=lambda item: (item[0], item[1].casefold()))[1] if matches else ""
        if matched:
            LOGGER.info("Index selected: %s", Path(matched.replace("\\", "/")).name)
        else:
            LOGGER.info("No index selected.")
        return {
            "sid": sid,
            "loaded": True,
            "n_spk": n_spk,
            "max_spk": max(0, n_spk - 1),
            "if_f0": if_f0,
            "tgt_sr": tgt_sr,
            "version": version,
            "vocoder": vocoder,
            "embedder_model": embedder_model,
            "matched_index": matched,
            "models": models,
            "indexes": indexes,
            "error": "",
        }

    def build_inference_options(
        self,
        *,
        split_audio: bool = False,
        autotune: bool = False,
        autotune_strength: float = 1.0,
        proposed_pitch: bool = False,
        target_pitch: float = 155,
        clean_audio: bool = False,
        clean_strength: float = 0.5,
        formant: bool = False,
        formant_ratio: float = 1.0,
        post_process: bool = False,
        effects: list[str] | None = None,
        post_pitch: float = 0,
        gain_db: float = 0,
        limiter_db: float = -6,
        embedder_model: str = AUTO_INFERENCE_EMBEDDER,
        custom_embedder: str | None = None,
        high_register: bool = False,
        high_mode: str = "true_pitch",
        high_ceiling: float = 1250,
        high_threshold: float = 1040,
        high_sensitivity: str = "Balanced",
        high_minimum_ms: float = 60,
    ) -> dict:
        if embedder_model == "custom":
            if not custom_embedder:
                raise ValueError("Select or install a custom embedder first.")
            embedder_value = "custom:" + custom_embedder
        elif embedder_model == AUTO_INFERENCE_EMBEDDER or not embedder_model:
            embedder_value = None
        else:
            embedder_value = embedder_model

        return {
            "embedder_model": embedder_value,
            "rmvpe_high_register": (
                (high_mode, high_ceiling, high_threshold, high_sensitivity, high_minimum_ms)
                if high_register
                else None
            ),
            "split_audio": bool(split_audio),
            "autotune_strength": float(autotune_strength) if autotune else None,
            "proposed_pitch_hz": float(target_pitch) if proposed_pitch else None,
            "clean_audio": bool(clean_audio),
            "clean_strength": float(clean_strength),
            "formant_ratio": float(formant_ratio) if formant else None,
            "post_process": bool(post_process),
            "effects": list(effects or []),
            "post_pitch": float(post_pitch),
            "gain_db": float(gain_db),
            "limiter_db": float(limiter_db),
        }

    def convert_single(
        self,
        *,
        speaker_id: int,
        input_audio_path: str,
        pitch: int,
        f0_file_path: str | None,
        f0_method: str,
        file_index: str,
        auto_index: str,
        index_rate: float,
        filter_radius: int,
        resample_sr: int,
        rms_mix_rate: float,
        protect: float,
        output_format: str,
        options: dict,
    ) -> tuple[str, str | None]:
        self.ensure_paths()
        from ilaria_inference_export import EXPORT_FORMATS, write_inference_export

        self.gate.enter("audio conversion")
        try:
            fmt = str(output_format or "wav").lower()
            if fmt not in EXPORT_FORMATS:
                raise ValueError("Choose WAV, MP3, FLAC, OGG or M4A.")
            with self.voice_lock:
                message, audio = self.vc.vc_single(
                    int(speaker_id),
                    input_audio_path or None,
                    int(pitch),
                    f0_file_path or None,
                    f0_method,
                    file_index or "",
                    auto_index or "",
                    float(index_rate),
                    int(filter_radius),
                    int(resample_sr),
                    float(rms_mix_rate),
                    float(protect),
                    inference_options=options,
                )
                if audio is None:
                    return message, None
                name = Path(self.loaded_voice or "Voice").stem + " output"
                folder = Path(tempfile.mkdtemp(prefix="inference-", dir=self.temp_dir))
                out_path = folder / f"{name}.{fmt}"
                try:
                    if isinstance(audio, Path):
                        shutil.copyfile(audio, out_path)
                    else:
                        rate, samples = audio
                        write_inference_export(out_path, samples, rate)
                except Exception as exc:
                    shutil.rmtree(folder, ignore_errors=True)
                    return f"Export failed. {exc}", None
                return message, str(out_path)
        finally:
            self.gate.leave("audio conversion")

    def convert_batch(
        self,
        *,
        speaker_id: int,
        folder_path: str,
        output_folder: str,
        audio_paths: list[str],
        pitch: int,
        f0_method: str,
        file_index: str,
        auto_index: str,
        index_rate: float,
        filter_radius: int,
        resample_sr: int,
        rms_mix_rate: float,
        protect: float,
        output_format: str,
        options: dict,
    ):
        self.ensure_paths()
        self.gate.enter("batch conversion")
        try:
            paths = [SimpleNamespace(name=p) for p in audio_paths if p]
            results = self.vc.vc_multi(
                int(speaker_id),
                folder_path or "",
                output_folder or "InferOutput",
                paths,
                int(pitch),
                f0_method,
                file_index or "",
                auto_index or "",
                float(index_rate),
                int(filter_radius),
                int(resample_sr),
                float(rms_mix_rate),
                float(protect),
                output_format or "flac",
                return_audio=True,
                inference_options=options,
                return_export=True,
            )
            last_audio = None
            for message, audio in results:
                out_str = str(audio) if audio is not None else None
                if audio is not last_audio:
                    last_audio = audio
                yield message, out_str
        finally:
            self.gate.leave("batch conversion")

    def preview_rmvpe_high_register(
        self,
        audio_path: str,
        mode: str,
        ceiling: float,
        threshold: float,
        sensitivity: str,
        minimum_ms: float,
    ) -> bytes:
        self.ensure_paths()
        import numpy as np
        from matplotlib.figure import Figure
        from infer.lib.audio import load_audio
        from ilaria_inference_pipeline import _get_rmvpe
        from ilaria_rmvpe_high_register import HOP, SAMPLE_RATE, correct_high_register

        if not audio_path or not Path(audio_path).is_file():
            raise ValueError("Choose an audio file before previewing its pitch.")
        audio = load_audio(audio_path, SAMPLE_RATE)[: 30 * SAMPLE_RATE]
        if len(audio) < HOP:
            raise ValueError("The audio is too short to extract pitch.")
        model = _get_rmvpe(self.config.device, self.config.is_half)

        def estimate(samples):
            return model.infer_from_audio(samples, thred=0.03)

        original = estimate(audio)
        corrected = correct_high_register(
            audio, original, estimate, mode, ceiling, threshold, sensitivity, minimum_ms
        )
        clock = np.arange(len(original)) * HOP / SAMPLE_RATE
        figure = Figure(figsize=(8.2, 2.8), dpi=110)
        axes = figure.subplots()
        axes.plot(clock, np.where(original > 0, original, np.nan), label="Original")
        axes.plot(clock, np.where(corrected > 0, corrected, np.nan), "--", label="Corrected")
        axes.set(xlabel="Time (s)", ylabel="F0 (Hz)", title="RMVPE High Register F0 Comparison")
        axes.legend()
        figure.tight_layout()
        return _fig_to_png_bytes(figure)

    def install_custom_embedder(self, folder: str, bin_path: str, json_path: str) -> tuple[str, list[str]]:
        self.ensure_paths()
        from ilaria_embedders import custom_embedder_names, install_custom_embedder

        if not bin_path or not json_path:
            raise ValueError("Choose both the .bin weights and the config.json file.")
        for p, suffix in ((bin_path, ".bin"), (json_path, ".json")):
            if Path(p).suffix.casefold() != suffix:
                raise ValueError(f"Choose a {suffix} file for that input.")
        self.gate.enter("embedder installation")
        try:
            installed = install_custom_embedder(self.now_dir, folder, bin_path, json_path)
        finally:
            self.gate.leave("embedder installation")
        return f"Installed custom embedder: {installed}", list(custom_embedder_names(self.now_dir))

    # ------------------------------------------------------------------
    # Text-to-Speech
    # ------------------------------------------------------------------
    def tts_default_catalog(self) -> tuple[list[dict], list[str], list[str]]:
        self.ensure_paths()
        import ilaria_tts
        from ilaria_tts_elevenlabs import MODELS as ELEVEN_MODELS

        catalog = list(ilaria_tts.DEFAULT_VOICES)
        locales = [ilaria_tts.ALL_LANGUAGES] + sorted({ilaria_tts.language(v) for v in catalog})
        return catalog, locales, list(ELEVEN_MODELS)

    def tts_load_catalog(self, engine: str, refresh: bool = False, api_key: str = "") -> dict:
        self.ensure_paths()
        import ilaria_tts
        from ilaria_tts_kokoro import KOKORO

        catalog = ilaria_tts.voices(
            engine,
            refresh or (engine == ilaria_tts.ELEVENLABS and bool(os.getenv("ELEVENLABS_API_KEY"))),
            api_key,
        )
        locales = [ilaria_tts.ALL_LANGUAGES] + sorted({ilaria_tts.language(v) for v in catalog})
        genders = [ilaria_tts.ALL_GENDERS] + sorted({v["Gender"] for v in catalog})
        if not catalog:
            if engine == ilaria_tts.ELEVENLABS:
                msg = (
                    "No voices are available for this ElevenLabs account."
                    if refresh
                    else "Enter an ElevenLabs API key and click Refresh voices."
                )
            else:
                msg = "Install a Windows desktop speech voice to use this engine."
        else:
            msg = f"{len(catalog)} voices available."
        return {
            "catalog": catalog,
            "locales": locales,
            "genders": genders,
            "message": msg,
            "is_kokoro": engine == KOKORO,
            "is_elevenlabs": engine == ilaria_tts.ELEVENLABS,
            "is_edge": engine == ilaria_tts.EDGE,
        }

    def tts_voice_choices(self, catalog: list[dict], locale: str, gender: str) -> list[str]:
        self.ensure_paths()
        import ilaria_tts
        return ilaria_tts.voice_choices(catalog, locale, gender)

    def tts_install_kokoro(self):
        self.ensure_paths()
        from ilaria_tts_kokoro import install
        self.gate.enter("Kokoro installation")
        try:
            yield from install(self.now_dir)
        finally:
            self.gate.leave("Kokoro installation")

    def tts_generate(
        self,
        *,
        text: str,
        engine: str,
        voice: str,
        rate: int,
        volume: int,
        source_pitch: int,
        apply_rvc: bool,
        output_format: str,
        api_key: str,
        eleven_model: str,
        manual_voice: str,
        catalog: list[dict],
        speaker: int,
        rvc_pitch: int,
        f0_method: str,
        index_path: str,
        index_ratio: float,
        filter_radius: int,
        sample_rate_str: str,
        rms_mix: float,
        protect: float,
    ):
        self.ensure_paths()
        import ilaria_tts

        self.gate.enter("text to speech")
        try:
            if engine == ilaria_tts.ELEVENLABS:
                voice = (manual_voice or "").strip() or next(
                    (item.get("VoiceId") for item in catalog if item["ShortName"] == voice),
                    None,
                )

            def _convert(audio_path):
                with self.voice_lock:
                    if not self.loaded_voice or getattr(self.vc, "net_g", None) is None:
                        return "The selected model is not loaded. Select a Voice Model first.", None
                    spk = int(speaker or 0)
                    if not 0 <= spk < self.vc.cpt["config"][-3]:
                        return "Choose a Speaker ID supported by this model.", None
                    sr = 0 if sample_rate_str == "Model default" else int(sample_rate_str)
                    msg, audio = self.vc.vc_single(
                        spk,
                        audio_path,
                        int(rvc_pitch),
                        None,
                        f0_method,
                        "",
                        index_path or "",
                        float(index_ratio),
                        int(filter_radius),
                        sr,
                        float(rms_mix),
                        float(protect),
                    )
                    if audio is None and msg.startswith("Traceback"):
                        msg = "RVC conversion failed. " + msg.strip().splitlines()[-1]
                    return msg, audio

            if apply_rvc and (not self.loaded_voice or getattr(self.vc, "net_g", None) is None):
                yield "Select a Voice Model first or turn off RVC conversion.", None, None, None
                return

            yield from ilaria_tts.generate(
                self.now_dir,
                _convert,
                text,
                engine,
                voice,
                rate,
                volume,
                source_pitch,
                apply_rvc,
                output_format or "WAV",
                api_key,
                eleven_model,
            )
        finally:
            self.gate.leave("text to speech")

    # ------------------------------------------------------------------
    # Training Controls, Precision & Workflow
    # ------------------------------------------------------------------
    def update_training_controls(
        self,
        *,
        vocoder: str,
        rate: str,
        pitch: bool,
        embedder: str,
        target: str,
        cache: bool,
        precision: str,
        pretrain: str,
        generator: str,
        discriminator: str,
        method: str,
        preview: bool,
    ) -> dict:
        self.ensure_paths()
        from ilaria_training_controls import control_updates

        cache_str = "Yes" if cache else "No"
        res = control_updates(
            self.now_dir,
            "v2",
            vocoder,
            rate,
            pitch,
            embedder,
            target,
            cache_str,
            precision,
            pretrain,
            generator,
            discriminator,
            method,
            preview,
            cuda=bool(self.startup_training_devices),
            no_value="No",
            gpu_pitch=self.f0_gpu_visible,
        )
        # res tuple order matches ilaria_training_controls.py lines 45-66
        return {
            "rate": res[0],
            "pitch": res[1],
            "vocoder": res[2],
            "embedder": res[3],
            "cache": res[4],
            "precision": res[5],
            "pretrain": res[6],
            "generator": res[7],
            "discriminator": res[8],
            "pretrain_status": res[9],
            "method": res[10],
            "gpus_rmvpe": res[11],
            "epochs_visible": bool(res[12].get("visible", True)),
            "steps_visible": bool(res[13].get("visible", False)),
            "preview_controls_visible": bool(res[14].get("visible", False)),
            "cuda_interactive": bool(res[18].get("interactive", True)),
        }

    def update_precision_selector(
        self, gpu_ids: str, model: str, automatic: bool, selection: str, change_saved: bool = False
    ) -> tuple[list[str], str, bool, str]:
        self.ensure_paths()
        import torch
        from ilaria_training_precision import (
            PRECISIONS,
            automatic_precision,
            available_precisions,
            describe_cuda,
            precision_preference,
            saved_precision,
        )

        devices = describe_cuda(torch.cuda, gpu_ids)
        choices = available_precisions(devices)
        previous = saved_precision(self.now_dir, model) if model else None
        keep_previous = bool(previous and (automatic or not change_saved))
        notebook_train = os.environ.get("ILARIA_TRAIN_PRECISION") == "Auto"
        if keep_previous:
            preferred, mode = previous, "Saved training"
        elif automatic:
            preferred, mode = automatic_precision(devices, notebook_train), "Automatic"
        else:
            preferred, mode = precision_preference(self.precision_preference_path) or selection, "Manual"
        status = f"{preferred} ({mode})"
        value = preferred if preferred in choices else "FP32"
        if preferred not in choices:
            status = f"{preferred} is unavailable for these GPUs. Select a supported precision for this run."
        elif "BF16" not in choices:
            status += " | BF16 requires native support on every selected CUDA GPU."
        interactive = (not automatic) and (not keep_previous) and (len(choices) > 1)
        return choices, value, interactive, status

    def store_precision_selection(
        self, gpu_ids: str, model: str, automatic: bool, selection: str, change_saved: bool
    ) -> tuple[list[str], str, bool, str]:
        self.ensure_paths()
        from ilaria_training_precision import PRECISIONS, save_precision_preference

        if automatic:
            save_precision_preference(self.precision_preference_path, None)
        elif selection in PRECISIONS:
            save_precision_preference(self.precision_preference_path, selection)
        return self.update_precision_selector(gpu_ids, model, automatic, selection, change_saved)

    def describe_training_embedder(self, selected: str) -> str:
        self.ensure_paths()
        from ilaria_embedders import validate_training_embedder
        try:
            validate_training_embedder(self.now_dir, selected, "v2")
            return f"{selected} is installed."
        except ValueError as exc:
            return str(exc)

    def _precision_for_training(self, model: str, devices, automatic: bool, selected: str, change_saved: bool = False) -> str:
        from ilaria_training_precision import automatic_precision, saved_precision, validate_device_precision

        previous = saved_precision(self.now_dir, model)
        notebook_train = os.environ.get("ILARIA_TRAIN_PRECISION") == "Auto"
        if previous and (automatic or not change_saved):
            selected = previous
        elif automatic:
            selected = automatic_precision(devices, notebook_train)
        validate_device_precision(selected, devices)
        return selected

    def _check_saved_training_sample_rate(self, exp_dir: str, sample_rate: str) -> None:
        config_path = os.path.join(exp_dir, "config.json")
        try:
            with open(config_path, "r", encoding="utf-8") as stream:
                saved_rate = int(json.load(stream)["data"]["sampling_rate"])
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                "Cannot read the saved training configuration. Restore it or use a new Model Name."
            ) from error
        selected_rate = SR_DICT[sample_rate]
        if saved_rate != selected_rate:
            raise ValueError(
                f"This Model Name uses {saved_rate / 1000:g} kHz, but you selected "
                f"{selected_rate / 1000:g} kHz. Keep the original Sample Rate or use "
                "a new Model Name and run Process Data and Feature Extraction again."
            )

    def _training_dataset_error(self, dataset_path: str) -> str | None:
        from ilaria_dataset_upload import validate_dataset_path
        try:
            validate_dataset_path(dataset_path, self.now_dir)
            return None
        except ValueError as err:
            return "Error: " + str(err)
        except OSError:
            return "Error: Cannot read dataset folder."

    def _preprocess_percentage(self, log: str, dataset: str) -> float:
        total = len(os.listdir(dataset))
        progress = {}
        for line in log.splitlines():
            path, _, status = line.partition("->")
            if status == "Suc.":
                progress[path] = 100.0
            elif status.startswith("Progress:"):
                try:
                    progress[path] = float(status.partition(":")[2].split(" | ", 1)[0])
                except ValueError:
                    pass
        return min(99.9, sum(progress.values()) / total) if total else 0.0

    def _feature_percentage(self, exp_dir: str, version: str, with_pitch: bool) -> float:
        root = os.path.join(self.now_dir, "logs", exp_dir)
        wav_dir = os.path.join(root, "1_16k_wavs")
        if not os.path.isdir(wav_dir):
            return 0.0
        wavs = [name for name in os.listdir(wav_dir) if name.endswith(".wav")]
        if not wavs:
            return 0.0

        def names(folder):
            p = os.path.join(root, folder)
            return set(os.listdir(p)) if os.path.isdir(p) else set()

        features = names("3_feature256" if version == "v1" else "3_feature768")
        done = sum(name[:-4] + ".npy" in features for name in wavs)
        total = len(wavs)
        if with_pitch:
            coarse, fine = names("2a_f0"), names("2b-f0nsf")
            done += sum(name + ".npy" in coarse and name + ".npy" in fine for name in wavs)
            total *= 2
        return min(99.9, done / total * 100.0)

    def _compact_workflow_log(self, log: str, stage: str, finished: bool = False, successful: bool = True, percentage: float = 0.0) -> str:
        title = "Pre-Process" if stage == "preprocess" else "Feature Extraction"
        if "Traceback (most recent call last)" in log or not successful:
            return title + " failed; check " + ("preprocess.log" if stage == "preprocess" else "extract_f0_feature.log")
        if finished:
            return title + " done! | 100.0%"
        status = (
            "start preprocess"
            if stage == "preprocess"
            else ("F0: preparing pitch extraction..." if stage == "f0" else "Extracting audio features...")
        )
        for line in log.splitlines():
            line = line.strip()
            if not line or line.startswith("['"):
                continue
            if stage == "preprocess":
                if "->Suc." in line:
                    status = "Pre-Process: " + line.split("->", 1)[0].replace("\\", "/").rsplit("/", 1)[-1]
                elif "->Progress:" in line:
                    path, _, detail = line.partition("->Progress:")
                    fraction, _, action = detail.partition(" | ")
                    filename = path.replace("\\", "/").rsplit("/", 1)[-1]
                    status = f"{action}: {filename} ({fraction}% of file)"
                elif line == "start preprocess":
                    status = "Pre-Process: scanning dataset..."
            elif stage == "f0":
                match = re.search(r"f0ing,now-(\d+),all-(\d+),-(.+)", line)
                if match:
                    filename = match.group(3).replace("\\", "/").rsplit("/", 1)[-1]
                    status = "F0 pitch extraction: " + filename
            else:
                match = re.search(r"now-(\d+),all-(\d+),([^,]+)", line)
                if match:
                    status = "Extracting audio features: " + match.group(3)
                elif line.startswith("load model(s)"):
                    status = "Loading HuBERT feature model..."
                elif line.startswith("move model"):
                    status = "Preparing HuBERT feature model..."
        return f"{status} | {percentage:.1f}%"

    def _start_logged_worker(self, command):
        process = self.gate.process(
            command, cwd=self.now_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )

        def drain_output():
            with process.stdout as stream:
                for line in stream:
                    LOGGER.info("%s | %s", Path(command[1]).name,
                                line.decode("utf-8", errors="replace").rstrip())

        threading.Thread(target=drain_output, name="Ilaria worker log", daemon=True).start()
        return process

    def preprocess_dataset(self, trainset_dir: str, exp_dir: str, sr: str, n_p: int):
        self.ensure_paths()
        from ilaria_dataset_upload import validate_dataset_path

        self.gate.enter("data preprocessing")
        try:
            if self.training_queue is not None and self.training_queue.blocks_manual():
                yield "Error: The training queue is running. Pause it before starting a manual step."
                return
            try:
                trainset_dir = validate_dataset_path(trainset_dir, self.now_dir)
            except (OSError, ValueError) as error:
                yield "Error: " + (str(error) if isinstance(error, ValueError) else "Cannot read dataset folder.")
                return
            if not str(exp_dir or "").strip():
                yield "Enter a Model Name in Training before starting this step."
                return
            try:
                self._check_saved_training_sample_rate(os.path.join(self.now_dir, "logs", exp_dir), sr)
            except ValueError as error:
                yield "Pre-Process error: " + str(error)
                return

            n_p = max(1, min(MAX_CPU_THREADS, int(n_p)))
            sr_val = SR_DICT[sr]
            log_dir = Path(self.now_dir) / "logs" / exp_dir
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / "preprocess.log"
            log_file.write_text("", encoding="utf-8")
            per = 3.0 if self.config.is_half else 3.7
            cmd = [
                self.python_executable,
                "infer/modules/train/preprocess.py",
                str(trainset_dir),
                str(sr_val),
                str(n_p),
                str(log_dir),
                str(self.config.noparallel),
                f"{per:.1f}",
            ]
            LOGGER.info("Preprocess command: %s", cmd)
            p = self._start_logged_worker(cmd)
            while p.poll() is None:
                log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
                yield self._compact_workflow_log(
                    log, "preprocess", percentage=self._preprocess_percentage(log, trainset_dir)
                )
                time.sleep(0.75)
            log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
            yield self._compact_workflow_log(
                log, "preprocess", finished=True, successful=(p.returncode == 0 and "end preprocess" in log)
            )
        finally:
            self.gate.leave("data preprocessing")

    def extract_f0_feature(
        self,
        gpus: str,
        n_p: int,
        f0method: str,
        if_f0: bool,
        exp_dir: str,
        version19: str,
        gpus_rmvpe: str,
        precision: str = "FP32",
        dataset_path: str = "datasets",
        embedder_model: str = "contentvec",
    ):
        self.ensure_paths()
        import torch
        from ilaria_embedders import check_feature_embedder, save_feature_embedder, validate_training_embedder
        from ilaria_training_precision import PRECISIONS

        self.gate.enter("feature extraction")
        try:
            if self.training_queue is not None and self.training_queue.blocks_manual():
                yield "Error: The training queue is running. Pause it before starting a manual step."
                return
            err = self._training_dataset_error(dataset_path)
            if err:
                yield err
                return
            if not str(exp_dir or "").strip():
                yield "Enter a Model Name in Training before starting this step."
                return
            audio_dir = Path(self.now_dir) / "logs" / str(exp_dir) / "1_16k_wavs"
            if not audio_dir.is_dir() or not any(
                p.is_file() and p.suffix.lower() == ".wav" and p.stat().st_size > 0 for p in audio_dir.iterdir()
            ):
                yield "Error: Run 1. Process Data first."
                return
            if precision not in PRECISIONS:
                yield "Choose BF16, FP16 or FP32 in Training Settings."
                return
            if precision == "FP16" and not torch.cuda.is_available():
                yield "FP16 requires a CUDA GPU. Select FP32 in Training Settings."
                return
            try:
                check_feature_embedder(Path(self.now_dir) / "logs" / str(exp_dir), embedder_model, version19)
                validate_training_embedder(self.now_dir, embedder_model, version19)
                save_feature_embedder(Path(self.now_dir) / "logs" / str(exp_dir), embedder_model)
            except (OSError, ValueError) as error:
                yield "Feature Extraction error: " + str(error)
                return

            f0method = "pm" if f0method == "parselmouth" else f0method
            n_p = max(1, min(MAX_CPU_THREADS, int(n_p)))
            gpu_list = (gpus or "0").split("-")
            log_dir = Path(self.now_dir) / "logs" / str(exp_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / "extract_f0_feature.log"
            log_file.write_text("", encoding="utf-8")

            if if_f0:
                if f0method != "rmvpe_gpu":
                    if f0method in ("swift", "beatrice", "fcpe"):
                        cmd = [
                            self.python_executable,
                            str(self.app_root / "ilaria" / "ilaria_pitch.py"),
                            "--extract",
                            str(log_dir),
                            f0method,
                        ]
                    else:
                        cmd = [
                            self.python_executable,
                            "infer/modules/train/extract/extract_f0_print.py",
                            str(log_dir),
                            str(n_p),
                            str(f0method),
                        ]
                    ps = [self._start_logged_worker(cmd)]
                else:
                    if gpus_rmvpe != "-":
                        rmvpe_gpus = [g for g in (gpus_rmvpe or "0").split("-") if g != ""] or ["0"]
                        leng = len(rmvpe_gpus)
                        ps = []
                        for idx, n_g in enumerate(rmvpe_gpus):
                            cmd = [
                                self.python_executable,
                                "infer/modules/train/extract/extract_f0_rmvpe.py",
                                str(leng),
                                str(idx),
                                str(n_g),
                                str(log_dir),
                                str(precision == "FP16"),
                            ]
                            ps.append(self._start_logged_worker(cmd))
                    else:
                        cmd = [
                            self.python_executable,
                            "infer/modules/train/extract/extract_f0_rmvpe_dml.py",
                            str(log_dir),
                        ]
                        ps = [self._start_logged_worker(cmd)]

                while any(proc.poll() is None for proc in ps):
                    log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
                    yield self._compact_workflow_log(
                        log, "f0", percentage=self._feature_percentage(exp_dir, version19, if_f0)
                    )
                    time.sleep(0.75)

                log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
                yield self._compact_workflow_log(
                    log, "f0", percentage=self._feature_percentage(exp_dir, version19, if_f0)
                )
                if any(proc.returncode != 0 for proc in ps) or "f0fail-" in log or "Traceback (most recent call last)" in log:
                    yield "Feature Extraction failed; check extract_f0_feature.log."
                    return

            leng = len(gpu_list)
            ps = []
            for idx, n_g in enumerate(gpu_list):
                cmd = [
                    self.python_executable,
                    "infer/modules/train/extract_feature_print.py",
                    str(self.config.device),
                    str(leng),
                    str(idx),
                    str(n_g),
                    str(log_dir),
                    str(version19),
                    "--precision",
                    str(precision),
                    "--embedder",
                    str(embedder_model),
                ]
                ps.append(self._start_logged_worker(cmd))

            while any(proc.poll() is None for proc in ps):
                log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
                yield self._compact_workflow_log(
                    log, "feature", percentage=self._feature_percentage(exp_dir, version19, if_f0)
                )
                time.sleep(0.75)

            log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
            success = (
                all(proc.returncode == 0 for proc in ps)
                and "all-feature-done" in log
                and "Traceback (most recent call last)" not in log
            )
            if success:
                save_feature_embedder(log_dir, embedder_model)
            yield self._compact_workflow_log(log, "feature", finished=True, successful=success)
        finally:
            self.gate.leave("feature extraction")

    def train_index(self, exp_dir1: str, version19: str = "v2", dataset_path: str = "datasets", index_algorithm: str = "Auto"):
        self.ensure_paths()
        import numpy as np
        from ilaria_index_algorithm import ivf_list_count, prepare_index_features
        from ilaria_model_paths import models_root

        self.gate.enter("index training")
        try:
            if self.training_queue is not None and self.training_queue.blocks_manual():
                yield "Error: The training queue is running. Pause it before starting a manual step."
                return
            err = self._training_dataset_error(dataset_path)
            if err:
                yield err
                return
            if not str(exp_dir1 or "").strip():
                yield "Enter a Model Name in Training before starting this step."
                return
            if exp_dir1 in (".", "..") or any(char in exp_dir1 for char in '/\\:*?"<>|'):
                yield "Enter a Model Name without path separators or special filename characters."
                return
            exp_dir = Path(self.now_dir) / "logs" / exp_dir1
            exp_dir.mkdir(parents=True, exist_ok=True)
            feature_dir = exp_dir / ("3_feature256" if version19 == "v1" else "3_feature768")
            if not feature_dir.is_dir():
                yield "Error: Run 2. Feature Extraction first."
                return
            listdir_res = sorted(p.name for p in feature_dir.iterdir() if p.is_file())
            if not listdir_res:
                yield "Error: Run 2. Feature Extraction first."
                return

            yield "Train Index: loading audio features... | 0.0%"
            npys = []
            for idx, name in enumerate(listdir_res, 1):
                npys.append(np.load(str(feature_dir / name)))
                if idx % 20 == 0 or idx == len(listdir_res):
                    yield f"Train Index: loading {name} | {20 * idx / len(listdir_res):.1f}%"
            big_npy = np.concatenate(npys, 0)
            idx_perm = np.arange(big_npy.shape[0])
            np.random.shuffle(idx_perm)
            big_npy = big_npy[idx_perm]

            try:
                big_npy = yield from prepare_index_features(big_npy, index_algorithm, self.config.n_cpu)
            except (ValueError, MemoryError) as error:
                yield "Train Index error: " + str(error)
                return

            np.save(str(exp_dir / "total_fea.npy"), big_npy)
            n_ivf = ivf_list_count(big_npy.shape[0])
            yield "Train Index: preparing index... | 40.0%"
            import faiss

            index = faiss.index_factory(256 if version19 == "v1" else 768, f"IVF{n_ivf},Flat")
            yield "Train Index: training index... | 40.0%"
            index_ivf = faiss.extract_index_ivf(index)
            index_ivf.nprobe = 1
            index.train(big_npy)
            faiss.write_index(
                index,
                str(exp_dir / f"trained_IVF{n_ivf}_Flat_nprobe_{index_ivf.nprobe}_{exp_dir1}_{version19}.index"),
            )

            yield "Train Index: adding audio features... | 60.0%"
            batch_add = 8192
            for i in range(0, big_npy.shape[0], batch_add):
                index.add(big_npy[i : i + batch_add])
                pct = 60.0 + 35.0 * min(i + batch_add, len(big_npy)) / len(big_npy)
                yield f"Train Index: adding audio features... | {pct:.1f}%"

            dest = models_root(self.now_dir) / exp_dir1
            dest.mkdir(parents=True, exist_ok=True)
            index_path = dest / f"added_IVF{n_ivf}_Flat_nprobe_{index_ivf.nprobe}_{exp_dir1}_{version19}.index"
            fd, temp_file = tempfile.mkstemp(prefix=".index-", suffix=".partial", dir=dest)
            os.close(fd)
            try:
                faiss.write_index(index, temp_file)
                os.replace(temp_file, index_path)
            finally:
                Path(temp_file).unlink(missing_ok=True)
            yield "Train Index done! | 100.0%"
        finally:
            self.gate.leave("index training")

    def _persist_training_precision(self, config_path: str, template: dict, precision: str, preview_config=None, training_options=None):
        import copy
        from ilaria_training_precision import PRECISIONS

        if precision not in PRECISIONS:
            raise ValueError("Choose BF16, FP16 or FP32.")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as stream:
                data = json.load(stream)
        else:
            data = copy.deepcopy(template)
        data["train"]["precision"] = precision
        data["train"]["fp16_run"] = precision == "FP16"
        if training_options is not None:
            data["train"].update(training_options)
        if preview_config is not None:
            data["ilaria_preview"] = preview_config
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=os.path.dirname(config_path), suffix=".tmp", delete=False
            ) as stream:
                temporary = stream.name
                json.dump(data, stream, ensure_ascii=False, indent=4, sort_keys=True)
                stream.write("\n")
            os.replace(temporary, config_path)
            return data
        finally:
            if temporary and os.path.exists(temporary):
                os.remove(temporary)

    def _stream_training_progress(self, process, log_path: str, total_epochs: int, offset: int = 0, total_steps: int | None = None):
        target_steps = int(total_steps) if total_steps is not None else None
        if target_steps is not None and target_steps < 1:
            raise ValueError("Total Steps must be positive.")
        current_epoch = 0
        step_completion_marker = None
        completed = 0
        completed_steps = 0
        pending = ""
        epoch_line = ""
        remaining = "measuring first epoch"
        estimated_finish = "calculating..."
        completion_marker = None
        stopped_marker = None

        def status(state="Training Info", completed_at=None, inactive=False):
            if target_steps is not None:
                return (
                    "%s: %.1f%% | Epochs: %s completed | Current Epoch: %s | Total Steps: %s/%s"
                    % (
                        state,
                        min(100.0, completed_steps / target_steps * 100.0),
                        completed,
                        current_epoch,
                        completed_steps,
                        target_steps,
                    )
                    + (
                        " | Completed at: " + completed_at
                        if completed_at
                        else "" if inactive else " | Remaining: %s | Estimated finish: %s" % (remaining, estimated_finish)
                    )
                    + ("\n" + epoch_line if epoch_line else "")
                )
            return (
                "%s: %.1f%% | Epochs: %s/%s | Total Steps: %s"
                % (state, completed / max(1, total_epochs) * 100.0, completed, total_epochs, completed_steps)
                + (
                    " | Completed at: " + completed_at
                    if completed_at
                    else "" if inactive else " | Remaining: %s | Estimated finish: %s" % (remaining, estimated_finish)
                )
                + ("\n" + epoch_line if epoch_line else "")
            )

        preview_manifest = Path(log_path).parent / "previews" / "previews.json"
        preview_modified = None
        yield status()
        while True:
            running = process.poll() is None
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as log:
                    log.seek(0, 2)
                    if log.tell() < offset:
                        offset = 0
                        pending = ""
                    log.seek(offset)
                    chunk = log.read()
                    offset = log.tell()
            except FileNotFoundError:
                chunk = ""
            pending += chunk
            lines = pending.split("\n")
            pending = lines.pop()
            if not running and pending:
                lines.append(pending)
                pending = ""
            for line in lines:
                resumed = re.search(r"RESUMED! Epochs: (\d+) \| Total Steps: (\d+)", line)
                if resumed:
                    completed = int(resumed.group(1)) if target_steps is not None else min(total_epochs, int(resumed.group(1)))
                    completed_steps = int(resumed.group(2))
                    yield status()
                stopped = re.search(
                    r"STOPPED! Training saved \| Epoch: (\d+) \| Total Steps: (\d+) \| Saved at: (\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})",
                    line,
                )
                if stopped:
                    completed, completed_steps = int(stopped.group(1)), int(stopped.group(2))
                    stopped_marker = stopped.group(3)
                console = re.search(
                    r"Training Model: .* ====> Epoch: (\d+) \|\| Total Steps: (\d+) \|\| Time taken: \d+h \d{2}m  \d{2}s",
                    line,
                )
                if console:
                    current_epoch = int(console.group(1))
                    if target_steps is None:
                        completed = min(total_epochs, current_epoch)
                    completed_steps = int(console.group(2))
                    epoch_line = console.group(0)
                    LOGGER.info(epoch_line)
                step_progress = re.search(
                    r"STEP_PROGRESS! Total Steps: (\d+)/(\d+) \| Epoch: (\d+) \| Completed Epochs: (\d+) \| Remaining: ([^|]+) \| Estimated finish: (\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})",
                    line,
                )
                if step_progress and target_steps is not None and int(step_progress.group(2)) == target_steps:
                    completed_steps = int(step_progress.group(1))
                    current_epoch, completed = int(step_progress.group(3)), int(step_progress.group(4))
                    remaining, estimated_finish = step_progress.group(5).strip(), step_progress.group(6)
                    yield status("Finalizing model..." if completed_steps == target_steps else "Training Info")
                step_done = re.search(r"DONE! Step target reached \| Total Steps: (\d+)/(\d+)", line)
                if step_done:
                    step_completion_marker = (int(step_done.group(1)), int(step_done.group(2)))
                eta = re.search(r"ETA\(est\): ([^|]+)", line)
                finish = re.search(r"End\(est\): (\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})", line)
                if eta and finish and target_steps is None:
                    remaining = eta.group(1).strip()
                    estimated_finish = finish.group(1)
                    yield status("Finalizing model..." if completed == total_epochs else "Training Info")
                done = re.search(r"DONE! Training completed \| Completed at: (\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})", line)
                if done:
                    completion_marker = done.group(1)
            if not running:
                reached_target = (
                    (step_completion_marker == (target_steps, target_steps) and completed_steps == target_steps)
                    if target_steps is not None
                    else completed == total_epochs
                )
                success_code = process.returncode == 0 if target_steps is not None else process.returncode in (0, 2333333)
                if success_code and reached_target and completion_marker:
                    yield status("DONE! Training completed", completion_marker)
                elif process.returncode == 0 and stopped_marker:
                    message = (
                        f"STOPPED! Training saved | Epoch: {completed} | Total Steps: {completed_steps} | Saved at: {stopped_marker}"
                    )
                    yield message + "\nResume with the same Model Name and settings, then click 4. Train Pth."
                else:
                    yield status(
                        f"Training stopped; final model was not confirmed (exit code {process.returncode}); check train.log/training_console.log",
                        inactive=True,
                    )
                break
            try:
                modified = preview_manifest.stat().st_mtime_ns
            except OSError:
                modified = None
            if modified != preview_modified:
                preview_modified = modified
                yield status()
            time.sleep(0.25)

    def _run_train_subprocess(
        self,
        exp_dir1,
        sr2,
        if_f0_3,
        spk_id5,
        save_epoch10,
        total_epoch11,
        batch_size12,
        if_save_latest13,
        pretrained_G14,
        pretrained_D15,
        gpus16,
        if_cache_gpu17,
        if_save_every_weights18,
        version19,
        precision="FP32",
        preview_config=None,
        notification_options=None,
        training_options=None,
    ):
        import torch
        from ilaria_training_paths import training_row_key
        from ilaria_training_precision import describe_cuda, validate_device_precision

        if not str(exp_dir1 or "").strip():
            yield "Enter a Model Name in Training before starting this step."
            return
        try:
            validate_device_precision(precision, describe_cuda(torch.cuda, gpus16))
        except ValueError as error:
            yield "Training settings error: " + str(error)
            return
        yield f"Training precision: {precision}"
        options = training_options or {
            "vocoder": "HiFi-GAN",
            "embedder_model": "contentvec",
            "silent_training_files": 2,
            "training_target": "Epochs",
            "total_steps": 10000,
            "index_algorithm": "Auto",
        }
        exp_dir = f"{self.now_dir}/logs/{exp_dir1}"
        try:
            self._check_saved_training_sample_rate(exp_dir, sr2)
        except ValueError as error:
            yield "Training settings error: " + str(error)
            return
        os.makedirs(exp_dir, exist_ok=True)
        gt_wavs_dir = f"{exp_dir}/0_gt_wavs"
        feature_dir = f"{exp_dir}/3_feature256" if version19 == "v1" else f"{exp_dir}/3_feature768"
        required = [gt_wavs_dir, feature_dir]
        if if_f0_3:
            required.extend([os.path.join(exp_dir, "2a_f0"), os.path.join(exp_dir, "2b-f0nsf")])
        if any(not os.path.isdir(folder) for folder in required):
            yield "Error: Run Process Data and Feature Extraction first."
            return
        if if_f0_3:
            f0_dir = f"{exp_dir}/2a_f0"
            f0nsf_dir = f"{exp_dir}/2b-f0nsf"
            names = (
                set(name.split(".")[0] for name in os.listdir(gt_wavs_dir))
                & set(name.split(".")[0] for name in os.listdir(feature_dir))
                & set(name.split(".")[0] for name in os.listdir(f0_dir))
                & set(name.split(".")[0] for name in os.listdir(f0nsf_dir))
            )
        else:
            f0_dir = f0nsf_dir = ""
            names = set(name.split(".")[0] for name in os.listdir(gt_wavs_dir)) & set(
                name.split(".")[0] for name in os.listdir(feature_dir)
            )
        if not names:
            yield "Error: Run Process Data and Feature Extraction first."
            return

        opt = []
        for name in sorted(names):
            if if_f0_3:
                opt.append(
                    "%s/%s.wav|%s/%s.npy|%s/%s.wav.npy|%s/%s.wav.npy|%s"
                    % (
                        gt_wavs_dir.replace("\\", "\\\\"),
                        name,
                        feature_dir.replace("\\", "\\\\"),
                        name,
                        f0_dir.replace("\\", "\\\\"),
                        name,
                        f0nsf_dir.replace("\\", "\\\\"),
                        name,
                        spk_id5,
                    )
                )
            else:
                opt.append(
                    "%s/%s.wav|%s/%s.npy|%s"
                    % (
                        gt_wavs_dir.replace("\\", "\\\\"),
                        name,
                        feature_dir.replace("\\", "\\\\"),
                        name,
                        spk_id5,
                    )
                )
        fea_dim = 256 if version19 == "v1" else 768
        mute_audio = f"{self.now_dir}/logs/mute/0_gt_wavs/mute{sr2}.wav"
        if sr2 == "44.1k" and options["silent_training_files"]:
            try:
                from ilaria_vocoder import prepare_refinegan_mute
                mute_audio = str(prepare_refinegan_mute(self.now_dir)).replace("\\", "/")
            except (OSError, ValueError) as error:
                yield f"Cannot prepare the 44.1 kHz mute sample: {error}"
                return
        if if_f0_3:
            for _ in range(int(options["silent_training_files"])):
                opt.append(
                    "%s|%s/logs/mute/3_feature%s/mute.npy|%s/logs/mute/2a_f0/mute.wav.npy"
                    "|%s/logs/mute/2b-f0nsf/mute.wav.npy|%s"
                    % (mute_audio, self.now_dir, fea_dim, self.now_dir, self.now_dir, spk_id5)
                )
        else:
            for _ in range(int(options["silent_training_files"])):
                opt.append(
                    "%s|%s/logs/mute/3_feature%s/mute.npy|%s" % (mute_audio, self.now_dir, fea_dim, spk_id5)
                )
        if options["embedder_model"] == "spin-v2":
            opt = [line.replace("/logs/mute/3_feature", "/logs/mute_spin-v2/3_feature") for line in opt]
        if options["embedder_model"] not in ("contentvec", "spin-v2"):
            mute_feature = f"{self.now_dir}/logs/mute/3_feature{fea_dim}/mute.npy"
            custom_mute = f"{self.now_dir}/logs/{exp_dir1}/mute_custom.npy"
            opt = [line.replace(mute_feature, custom_mute) for line in opt]

        filelist_path = os.path.join(exp_dir, "filelist.txt")
        if os.path.isfile(os.path.join(exp_dir, "training-state", "latest.json")):
            try:
                with open(filelist_path, "r", encoding="utf-8") as stream:
                    previous_files = stream.read().splitlines()
            except OSError:
                yield "The resumable checkpoint is missing its filelist.txt. Restore the original experiment or use a new Model Name."
                return
            if sorted(training_row_key(row, self.now_dir) for row in previous_files) != sorted(
                training_row_key(row, self.now_dir) for row in opt
            ):
                yield "The prepared dataset or Speaker ID changed since this checkpoint. Restore the original settings and data, or use a new Model Name for fresh training."
                return
        else:
            shuffle(opt)
            with open(filelist_path, "w", encoding="utf-8") as stream:
                stream.write("\n".join(opt))

        config_path = f"v1/{sr2}.json" if (version19 == "v1" or sr2 == "40k") else f"v2/{sr2}.json"
        config_save_path = os.path.join(exp_dir, "config.json")
        try:
            if sr2 == "44.1k":
                from ilaria_vocoder import refinegan_44100_config
                template = refinegan_44100_config(self.config.json_config["v1/40k.json"])
            else:
                template = self.config.json_config[config_path]
            self._persist_training_precision(config_save_path, template, precision, preview_config, options)
        except (OSError, ValueError, KeyError, TypeError) as error:
            yield "Cannot update training precision: " + str(error)
            return

        save_latest_flag = int(if_save_latest13 in (True, "Yes", "是"))
        cache_gpu_flag = int(if_cache_gpu17 in (True, "Yes", "是"))
        save_every_flag = int(if_save_every_weights18 in (True, "Yes", "是"))
        cmd = [
            self.python_executable,
            "infer/modules/train/train.py",
            "-e",
            str(exp_dir1),
            "-sr",
            str(sr2),
            "-f0",
            str(int(bool(if_f0_3))),
            "-bs",
            str(int(batch_size12)),
            "-te",
            str(int(total_epoch11)),
            "-se",
            str(int(save_epoch10)),
            "-l",
            str(save_latest_flag),
            "-c",
            str(cache_gpu_flag),
            "-sw",
            str(save_every_flag),
            "-v",
            str(version19),
        ]
        if gpus16:
            cmd.extend(["-g", str(gpus16)])
        if pretrained_G14:
            cmd.extend(["-pg", str(pretrained_G14)])
        if pretrained_D15:
            cmd.extend(["-pd", str(pretrained_D15)])

        log_path = os.path.join(exp_dir, "train.log")
        log_offset = os.path.getsize(log_path) if os.path.exists(log_path) else 0
        with open(os.path.join(exp_dir, "training_console.log"), "ab", buffering=0) as console_log:
            try:
                p = self.gate.process(cmd, shell=False, cwd=self.now_dir, stdout=console_log, stderr=subprocess.STDOUT)
            except OSError:
                if notification_options:
                    try:
                        from ilaria_training_notifications import notify_training_event
                        res = notify_training_event(self.now_dir, exp_dir1, event="error", **notification_options)
                        if isinstance(res, dict) and res.get("_process") is not None:
                            with self.gate.lock:
                                self.gate.children.append(res["_process"])
                    except Exception:
                        pass
                raise
            self.training_session.attach(p, log_offset=log_offset)
            if notification_options:
                try:
                    from ilaria_training_notification_monitor import start_notification_monitor
                    start_notification_monitor(
                        p,
                        log_path,
                        int(total_epoch11),
                        log_offset,
                        self.now_dir,
                        exp_dir1,
                        gate=self.gate,
                        total_steps=options["total_steps"] if options["training_target"] == "Steps" else None,
                        **notification_options,
                    )
                except Exception:
                    LOGGER.debug("Optional training notification monitor could not start", exc_info=True)
            yield from self._stream_training_progress(
                p,
                log_path,
                int(total_epoch11),
                log_offset,
                total_steps=options["total_steps"] if options["training_target"] == "Steps" else None,
            )

    def train_pth(
        self,
        exp_dir1,
        sr2,
        if_f0_3,
        spk_id5,
        save_epoch10,
        total_epoch11,
        batch_size12,
        if_save_latest13,
        pretrained_G14,
        pretrained_D15,
        gpus16,
        if_cache_gpu17,
        if_save_every_weights18,
        version19="v2",
        precision="FP32",
        preview_enabled=False,
        preview_source=None,
        preview_every=10,
        preview_pitch=0,
        preview_method="rmvpe",
        notification_desktop=True,
        notification_sound=True,
        dataset_path="datasets",
        vocoder="HiFi-GAN",
        embedder_model="contentvec",
        silent_files=2,
        training_target="Epochs",
        total_steps=10000,
        index_algorithm="Auto",
        pretrain_selection="Auto (official pretrained for current settings)",
        automatic_precision_enabled=True,
        change_saved_precision=False,
        allow_queue=False,
        generator_ema=False,
    ):
        self.ensure_paths()
        import torch
        from ilaria_pretrain_selector import resolve_training_pretrain
        from ilaria_training_options import validate_options
        from ilaria_training_precision import describe_cuda
        from ilaria_training_preview import prepare_preview

        self.gate.enter("model training")
        try:
            if not allow_queue and self.training_queue is not None and self.training_queue.blocks_manual():
                yield "Error: The training queue is running. Pause it before starting a manual step.", "", None, []
                return
            err = self._training_dataset_error(dataset_path)
            if err:
                yield err, "", None, []
                return
            try:
                precision = self._precision_for_training(
                    exp_dir1,
                    describe_cuda(torch.cuda, gpus16),
                    automatic_precision_enabled,
                    precision,
                    change_saved_precision,
                )
                pretrained_G14, pretrained_D15 = resolve_training_pretrain(
                    pretrain_selection, sr2, if_f0_3, version19, self.now_dir, pretrained_G14, pretrained_D15
                )
                options = validate_options(
                    self.now_dir,
                    exp_dir1,
                    sr2,
                    if_f0_3,
                    version19,
                    vocoder,
                    embedder_model,
                    silent_files,
                    training_target,
                    total_steps,
                    index_algorithm,
                    pretrain_selection,
                    pretrained_G14,
                    pretrained_D15,
                    bool(if_cache_gpu17 in (True, "Yes", "是")),
                )
            except (OSError, ValueError, TypeError) as error:
                yield "Training settings error: " + str(error), "", None, []
                return

            options["generator_ema"] = training_target == "Steps" and bool(generator_ema)

            notif_opts = {
                "desktop": bool(notification_desktop),
                "sound": bool(notification_sound),
                "run_id": uuid.uuid4().hex,
            }
            try:
                with self.training_session.start(exp_dir1) as job:
                    try:
                        settings = prepare_preview(
                            self.now_dir,
                            job["folder"],
                            preview_enabled,
                            preview_source,
                            preview_every,
                            preview_pitch,
                            preview_method,
                        )
                    except Exception as error:
                        raise ValueError("Check Training previews: " + str(error)) from error
                    settings["speaker"] = int(spk_id5)
                    last_audio = object()
                    for text in self._run_train_subprocess(
                        exp_dir1,
                        sr2,
                        if_f0_3,
                        spk_id5,
                        save_epoch10,
                        total_epoch11,
                        batch_size12,
                        if_save_latest13,
                        pretrained_G14,
                        pretrained_D15,
                        gpus16,
                        if_cache_gpu17,
                        if_save_every_weights18,
                        version19,
                        precision,
                        settings,
                        notif_opts,
                        training_options=options,
                    ):
                        p_status, p_audio, p_choices = self.read_training_preview(job["name"])
                        emitted_audio = None if p_audio == last_audio else p_audio
                        if p_audio != last_audio:
                            last_audio = p_audio
                        yield text, p_status, emitted_audio, p_choices
            except (OSError, ValueError, RuntimeError) as error:
                yield "Training could not start or continue: " + str(error), "", None, []
        finally:
            self.gate.leave("model training")

    def stop_and_save_training(self) -> str:
        self.ensure_paths()
        try:
            return self.training_session.request_stop()
        except (OSError, ValueError) as error:
            return "Cannot request a stop: " + str(error)

    def is_training_active(self) -> bool:
        return bool(self.training_session and self.training_session.active_training())

    def read_training_preview(self, model_name: str, selected: str | None = None) -> tuple[str, str | None, list[str]]:
        self.ensure_paths()
        from ilaria_training_preview import latest_preview
        from ilaria_training_tools import experiment_path

        try:
            folder = experiment_path(self.now_dir, model_name)
            return latest_preview(folder, selected)
        except (OSError, ValueError, TypeError) as error:
            return f"Preview unavailable: {error}", None, []

    def test_training_alerts(self, desktop: bool = True, sound: bool = True) -> str:
        self.ensure_paths()
        from ilaria_training_notifications import test_notifications
        self.gate.enter("notification test")
        try:
            res = test_notifications(self.now_dir, desktop=bool(desktop), sound=bool(sound))
            worker = res.get("_process") if isinstance(res, dict) else None
            if worker is not None:
                with self.gate.lock:
                    self.gate.children.append(worker)
            return res.get("status", "Notification test requested.")
        finally:
            self.gate.leave("notification test")

    # ------------------------------------------------------------------
    # Dataset Upload, Checker & Queue
    # ------------------------------------------------------------------
    def import_training_dataset(self, file_paths: list[str], model_name: str = ""):
        self.ensure_paths()
        from ilaria_dataset_upload import import_dataset
        self.gate.enter("dataset import")
        try:
            uploads = [SimpleNamespace(name=p, orig_name=Path(p).name) for p in file_paths if p]
            yield from import_dataset(uploads, self.now_dir, model_name)
        finally:
            self.gate.leave("dataset import")

    def delete_training_dataset(self, selected: str, current_path: str) -> tuple[str, list[str], str]:
        self.ensure_paths()
        from ilaria_dataset_upload import list_datasets, remove_dataset

        with self.gate.lock:
            self.gate.prune_children()
            if self.gate.updating or self.gate.active or self.gate.children:
                return "Wait for current operations to finish before deleting a dataset.", list_datasets(self.now_dir), current_path
            target = (Path(self.now_dir) / "datasets" / str(selected or "")).resolve()
            msg = remove_dataset(self.now_dir, selected)
            cur = Path(str(current_path or "datasets"))
            if not cur.is_absolute():
                cur = Path(self.now_dir) / cur
            cur = cur.resolve()
            clear = (cur == target) or (target in cur.parents)
            return msg, list_datasets(self.now_dir), ("datasets" if clear else current_path)

    def scan_dataset(self, dataset: str, silence_db: float, silence_seconds: float, volume_tolerance: float):
        self.ensure_paths()
        from ilaria_dataset_checker import check_dataset

        self.gate.enter("dataset check")
        try:
            scan = {}

            def remember(folder, results):
                scan.update(folder=str(folder), results={item["name"]: item for item in results})

            for status, report in check_dataset(
                dataset, silence_db, silence_seconds, volume_tolerance, root=self.now_dir, on_complete=remember
            ):
                names = list(scan.get("results", {}))
                yield status, report, scan.copy(), names
        finally:
            self.gate.leave("dataset check")

    def preview_dataset_recording(self, scan: dict, name: str, offset: float, around_silence: bool) -> tuple[str, str | None]:
        self.ensure_paths()
        import soundfile as sf
        from ilaria_dataset_checker import preview_recording

        status, audio = preview_recording(self.now_dir, scan, name, offset, around_silence)
        if audio is None:
            return status, None
        rate, samples = audio
        prev_dir = self.temp_dir / "dataset-preview"
        prev_dir.mkdir(parents=True, exist_ok=True)
        out_path = prev_dir / f"preview-{uuid.uuid4().hex[:8]}.wav"
        sf.write(str(out_path), samples, int(rate), subtype="PCM_16", format="WAV")
        return status, str(out_path)

    def run_queued_training(self, job: dict):
        args = job["args"]
        prep = job["preparation"]
        model, rate, pitch_guidance, version, precision, dataset = (
            args[0],
            args[1],
            args[2],
            args[13],
            args[14],
            args[22],
        )
        model_folder = Path(self.now_dir) / "logs" / model
        resume = (model_folder / "training-state" / "latest.json").is_file() or (
            any(model_folder.glob("G_*.pth")) and any(model_folder.glob("D_*.pth"))
        )
        if job["auto_prepare"] and not resume:
            stages = [
                (
                    "1. Process Data",
                    self.preprocess_dataset(dataset, model, rate, prep["cpu"]),
                    "Pre-Process done!",
                ),
                (
                    "2. Feature Extraction",
                    self.extract_f0_feature(
                        prep["feature_gpus"],
                        prep["cpu"],
                        prep["pitch_method"],
                        pitch_guidance,
                        model,
                        version,
                        prep["pitch_gpus"],
                        precision,
                        dataset,
                        args[24],
                    ),
                    "Feature Extraction done!",
                ),
                (
                    "3. Train Index",
                    self.train_index(model, version, dataset, args[28]),
                    "Train Index done!",
                ),
            ]
            for title, operation, success in stages:
                last = ""
                try:
                    for status in operation:
                        last = str(status)
                        yield model + " | " + title + "\n" + last
                finally:
                    operation.close()
                if not last.startswith(success):
                    raise ValueError(title + ": " + (last or "No successful completion was reported."))
        elif resume:
            yield model + " | Resuming saved training; prepared data is kept."

        last = ""
        # Call train_pth with exact args from queue job (args[0..29])
        op = self.train_pth(
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
            args[6],
            args[7],
            args[8],
            args[9],
            args[10],
            args[11],
            args[12],
            args[13],
            args[14],
            args[15],
            args[16],
            args[17],
            args[18],
            args[19],
            args[20],
            args[21],
            args[22],
            args[23],
            args[24],
            args[25],
            args[26],
            args[27],
            args[28],
            args[29],
            automatic_precision_enabled=False,
            change_saved_precision=True,
            allow_queue=True,
            generator_ema=prep.get("generator_ema", False),
        )
        try:
            for result in op:
                last = str(result[0])
                yield model + " | 4. Train Pth\n" + last
        finally:
            op.close()
        if last.startswith("DONE! Training completed"):
            return "Completed"
        if last.startswith("STOPPED! Training saved"):
            return "Stopped"
        raise ValueError(last or "Training did not confirm completion.")

    def queue_add(
        self,
        *,
        exp_dir1,
        sr2,
        if_f0_3,
        spk_id5,
        save_epoch10,
        total_epoch11,
        batch_size12,
        if_save_latest13,
        pretrained_G14,
        pretrained_D15,
        gpus16,
        if_cache_gpu17,
        if_save_every_weights18,
        version19,
        training_precision,
        preview_enabled,
        preview_source,
        preview_every,
        preview_pitch,
        preview_method,
        notification_desktop,
        notification_sound,
        trainset_dir4,
        training_vocoder,
        training_embedder,
        silent_training_files,
        training_target_mode,
        training_total_steps,
        index_algorithm_control,
        pretrain_selector,
        np7,
        gpus6,
        gpus_rmvpe,
        f0method8,
        auto_prepare,
        automatic_precision_enabled,
        change_saved_precision,
        generator_ema=False,
    ) -> str:
        self.ensure_paths()
        import torch
        from ilaria_pretrain_selector import AUTO, FROZEN, NONE, resolve_training_pretrain
        from ilaria_training_precision import describe_cuda

        args = [
            exp_dir1,
            sr2,
            if_f0_3,
            spk_id5,
            save_epoch10,
            total_epoch11,
            batch_size12,
            if_save_latest13,
            pretrained_G14,
            pretrained_D15,
            gpus16,
            if_cache_gpu17,
            if_save_every_weights18,
            version19,
            training_precision,
            preview_enabled,
            preview_source,
            preview_every,
            preview_pitch,
            preview_method,
            notification_desktop,
            notification_sound,
            trainset_dir4,
            training_vocoder,
            training_embedder,
            silent_training_files,
            training_target_mode,
            training_total_steps,
            index_algorithm_control,
            pretrain_selector,
        ]
        with self.training_session.lock:
            self.training_session._prune()
            if (
                self.training_session.job
                and self.training_session.job["name"].casefold() == str(exp_dir1 or "").strip().casefold()
            ):
                return "This Model Name is already training. Use a different name for the next job."

        args[14] = self._precision_for_training(
            str(exp_dir1 or "").strip(),
            describe_cuda(torch.cuda, gpus16),
            automatic_precision_enabled,
            args[14],
            change_saved_precision,
        )
        if args[23] in ("RefineGAN", "MRF HiFi-GAN") and args[29] == AUTO:
            raise ValueError("Select a compatible pretrained pair or None before adding the job.")
        args[8], args[9] = resolve_training_pretrain(
            args[29], args[1], args[2], args[13], self.now_dir, args[8], args[9]
        )
        args[29] = FROZEN if args[29] != NONE else NONE
        self.training_queue.add(
            args,
            {
                "cpu": int(np7),
                "feature_gpus": gpus6,
                "pitch_gpus": gpus_rmvpe,
                "pitch_method": f0method8,
                "generator_ema": training_target_mode == "Steps" and bool(generator_ema),
            },
            auto_prepare,
        )
        return self.training_queue.message

    def queue_display(self, selected: str | None = None) -> dict:
        self.ensure_paths()
        with self.training_queue.lock:
            jobs = []
            choices = []
            for idx, job in enumerate(self.training_queue.jobs, 1):
                target = (
                    f"{job['args'][27]} steps"
                    if job["args"][26] == "Steps"
                    else f"{job['args'][5]} epochs"
                )
                label = f"{job['id']} | {job['name']} | {job['status']}"
                choices.append(label)
                jobs.append(
                    {
                        "order": idx,
                        "id": job["id"],
                        "name": job["name"],
                        "status": job["status"],
                        "target": target,
                        "batch": job["args"][6],
                        "precision": job["args"][14],
                        "label": label,
                        "log": job.get("log", ""),
                    }
                )
            _, log_text, _, sel_label = self.training_queue.display(selected)
            return {
                "jobs": jobs,
                "choices": choices,
                "selected": sel_label,
                "log": log_text,
                "running": self.training_queue.is_running(),
            }

    def queue_start(self) -> str:
        with self.gate.lock:
            self.gate.prune_children()
            if self.training_queue.is_running():
                return "The queue is already running."
            if self.gate.updating or self.gate.active or self.gate.children:
                return "Wait for current operations to finish before starting the queue."
            return self.training_queue.start()

    def queue_pause(self) -> str:
        return self.training_queue.pause()

    def queue_remove(self, selected: str) -> str:
        return self.training_queue.change(str(selected or "").split(" | ", 1)[0], "remove")

    def queue_retry(self, selected: str) -> str:
        return self.training_queue.change(str(selected or "").split(" | ", 1)[0], "retry")

    # ------------------------------------------------------------------
    # Dashboard & Diagnostics
    # ------------------------------------------------------------------
    def get_training_metrics(self, model_name: str) -> tuple[str, bytes | None, list]:
        self.ensure_paths()
        from ilaria_training_dashboard import training_metrics

        if not str(model_name or "").strip():
            return "Enter or select a Model Name first.", None, []
        status, fig, rows = training_metrics(self.now_dir, model_name)
        png = _fig_to_png_bytes(fig) if fig is not None else None
        return status, png, rows

    def get_live_training_metrics(self, model_name: str) -> dict:
        self.ensure_paths()
        from ilaria_training_dashboard import live_training_metrics

        active = self.training_session.active_training() if self.training_session else None
        target = active[0] if active else str(model_name or "").strip()
        if not target:
            return {"model": "", "active": False, "values": [], "status": "No model selected."}
        offset = active[1] if active and active[0] == target else None
        data = live_training_metrics(self.now_dir, target, offset)
        if active and not data.get("values"):
            data["status"] = f"{target} is training. Waiting for the first recorded values..."
        elif not data.get("values"):
            data["status"] = f"Last recorded values for {target} are unavailable."
        else:
            data["status"] = f"{target} is actively training." if active else f"Latest recorded values for {target}."
        return data

    def start_tensorboard(self) -> str | None:
        self.ensure_paths()
        active = self.training_session.active_training() if self.training_session else None
        return self.tensorboard_server.charts_url(active[0] if active else None)

    def stop_tensorboard(self) -> str:
        if self.tensorboard_server is None:
            return "TensorBoard stopped."
        return self.tensorboard_server.stop()

    def create_diagnostic_report(self, model_name: str) -> str:
        self.ensure_paths()
        from ilaria_training_dashboard import diagnostic_report
        return diagnostic_report(self.now_dir, model_name, self.version)

    # ------------------------------------------------------------------
    # Model Management, Merge, Weights, Export
    # ------------------------------------------------------------------
    def import_local_models(self, file_paths: list[str]):
        self.ensure_paths()
        from ilaria_model_import import import_model_files
        self.gate.enter("model import")
        try:
            uploads = [SimpleNamespace(name=p, orig_name=Path(p).name) for p in file_paths if p]
            yield from import_model_files(uploads, self.now_dir)
        finally:
            self.gate.leave("model import")

    def download_voice_models(self, url: str):
        self.ensure_paths()
        from ilaria_model_import import download_huggingface_models
        self.gate.enter("model download")
        try:
            yield from download_huggingface_models(url, self.now_dir)
        finally:
            self.gate.leave("model download")

    def download_embedder(self, name: str):
        self.ensure_paths()
        from ilaria_embedders import ensure_embedder
        from ilaria_hubert_assets import (
            KLM_VOCAL,
            PORTUGUESE_HUBERT,
            download_builtin_embedder,
            download_klm_vocal,
            download_portuguese_hubert,
            inference_embedder_installed,
        )

        if inference_embedder_installed(self.now_dir, name):
            yield f"{name} is already installed."
            return
        self.gate.enter("embedder download")
        try:
            yield f"Downloading {name}..."
            if name == "spin-v2":
                yield from ensure_embedder(self.now_dir, name)
            elif name == KLM_VOCAL:
                download_klm_vocal(self.now_dir)
            elif name == PORTUGUESE_HUBERT:
                download_portuguese_hubert(self.now_dir)
            else:
                download_builtin_embedder(self.now_dir, name)
            yield f"{name} is installed and ready."
        finally:
            self.gate.leave("embedder download")

    def embedder_download_choices(self) -> list[str]:
        self.ensure_paths()
        from ilaria_hubert_assets import HUBERT_EMBEDDERS, KLM_VOCAL, PORTUGUESE_HUBERT
        return [*HUBERT_EMBEDDERS, PORTUGUESE_HUBERT, "spin-v2", KLM_VOCAL]

    def download_pretrained(self, url: str, d_url: str = ""):
        self.ensure_paths()
        from ilaria_pretrain_download import download_pretrained
        self.gate.enter("pretrained download")
        try:
            yield from download_pretrained(url, self.now_dir, d_url)
        finally:
            self.gate.leave("pretrained download")

    def recommended_pretrained_choices(self) -> list[str]:
        self.ensure_paths()
        from ilaria_pretrain_catalog import choices
        return list(choices())

    def recommended_pretrained_info(self, label: str | None) -> str:
        self.ensure_paths()
        from ilaria_pretrain_catalog import describe
        return describe(label)

    def download_recommended_pretrained(self, label: str):
        self.ensure_paths()
        from ilaria_pretrain_catalog import download
        self.gate.enter("recommended pretrained download")
        try:
            yield from download(label, self.now_dir)
        finally:
            self.gate.leave("recommended pretrained download")

    def inspect_voice_model(self, name: str):
        self.ensure_paths()
        from ilaria_model_info import inspect_model
        self.gate.enter("model information")
        try:
            yield from inspect_model(name, self.now_dir)
        finally:
            self.gate.leave("model information")

    def inspect_merge_models(self, model_a: str, model_b: str):
        self.ensure_paths()
        from ilaria_model_merge import inspect_model_pair
        self.gate.enter("model inspection")
        try:
            yield from inspect_model_pair(model_a, model_b, self.now_dir)
        finally:
            self.gate.leave("model inspection")

    def merge_voice_models(self, model_a: str, model_b: str, percent: int, sample_rate: str, output_name: str, info: str, precision: str):
        self.ensure_paths()
        from ilaria_model_merge import merge_models
        self.gate.enter("model merging")
        try:
            selected_rate = "auto" if sample_rate == "Auto (from models)" else sample_rate
            yield from merge_models(model_a, model_b, float(percent) / 100.0, selected_rate, output_name, info, precision, self.now_dir)
        finally:
            self.gate.leave("model merging")

    def convert_model_weights(self, upload_path: str | None, output_format: str = "Auto", installed_model: str | None = None):
        self.ensure_paths()
        from ilaria_model_paths import voice_path
        from ilaria_weight_converter import convert_model_file

        self.gate.enter("model weight conversion")
        try:
            upload = None
            if installed_model:
                if upload_path:
                    yield "Clear the uploaded file or the installed model selection before converting.", None
                    return
                try:
                    source = voice_path(self.weight_root, installed_model)
                except (OSError, ValueError) as error:
                    yield str(error), None
                    return
                upload = SimpleNamespace(name=str(source), orig_name=source.name)
            elif upload_path:
                p = Path(upload_path)
                upload = SimpleNamespace(name=str(p), orig_name=p.name)

            for status, result in convert_model_file(upload, self.temp_dir / "weight-conversions", output_format):
                yield status, result
        finally:
            self.gate.leave("model weight conversion")

    def install_converted_model(self, result_path: str | None) -> str:
        self.ensure_paths()
        from ilaria_weight_converter import move_converted_model
        self.gate.enter("converted model installation")
        try:
            return move_converted_model(result_path, self.temp_dir / "weight-conversions", self.weight_root, allow_other_formats=True)
        finally:
            self.gate.leave("converted model installation")

    def export_choices(self, selected: str | None = None) -> tuple[list[str], str | None, list[str], str | None]:
        self.ensure_paths()
        from ilaria_model_export import export_choices
        return export_choices(self.now_dir, selected)

    def export_voice_model(self, model: str, index: str | None):
        self.ensure_paths()
        from ilaria_model_export import export_model
        self.gate.enter("model export")
        try:
            yield from export_model(model, index, self.now_dir)
        finally:
            self.gate.leave("model export")

    # ------------------------------------------------------------------
    # Audio Analyzer
    # ------------------------------------------------------------------
    def analyze_audio_files(
        self,
        file_paths: list[str],
        start: float,
        end: float,
        silence_db: float,
        min_silence: float,
        clip_db: float,
        channel: str,
        scale: str,
        n_fft: int,
        db_range: float,
        show_pitch: bool,
        pitch_min: float,
        pitch_max: float,
        export_format: str,
    ):
        self.ensure_paths()
        from ilaria_audio_analyzer import analyze_uploads
        self.gate.enter("audio analysis")
        try:
            uploads = [SimpleNamespace(name=p, orig_name=Path(p).name) for p in file_paths if p]
            yield from analyze_uploads(
                self.now_dir,
                uploads,
                start,
                end,
                silence_db,
                min_silence,
                clip_db,
                channel,
                scale,
                int(n_fft),
                db_range,
                show_pitch,
                pitch_min,
                pitch_max,
                export_format,
            )
        finally:
            self.gate.leave("audio analysis")

    # ------------------------------------------------------------------
    # Hardware Advisor & Updater
    # ------------------------------------------------------------------
    def scan_hardware(self, sample_rate: str = "32k", precision: str = "Auto", selected_gpu: str = "Auto (largest compatible GPU)") -> dict:
        self.ensure_paths()
        from ilaria_hardware_probe import collect_hardware
        from ilaria_training_advisor import AUTO_GPU, gpu_choices, hardware_report, recommendation_report

        self.gate.enter("PC training advice")
        try:
            hardware = collect_hardware(self.now_dir)
            choices = gpu_choices(hardware)
            selected = selected_gpu if selected_gpu in choices else AUTO_GPU
            advice = recommendation_report(hardware, sample_rate, precision, selected)
            return {
                "status": f"PC check complete | Checked at: {hardware['checked_at']} | Training settings unchanged",
                "hardware_md": hardware_report(hardware),
                "advice_md": advice,
                "gpu_choices": choices,
                "selected_gpu": selected,
                "snapshot": hardware,
            }
        finally:
            self.gate.leave("PC training advice")

    def refresh_hardware_advice(self, snapshot: dict | None, sample_rate: str, precision: str, selected_gpu: str) -> tuple[str, str]:
        self.ensure_paths()
        from ilaria_training_advisor import recommendation_report
        if not snapshot:
            return "Click Scan PC and suggest settings first.", ""
        advice = recommendation_report(snapshot, sample_rate, precision, selected_gpu)
        return (
            f"Suggestions updated from the scan at {snapshot['checked_at']}; scan again to refresh free memory.",
            advice,
        )

    def check_updates(self) -> dict:
        self.ensure_paths()
        from ilaria_updater import check_update
        result = check_update(self.now_dir)
        notes = "\n".join("- " + str(item) for item in result.get("changelog", []))
        available = bool(result.get("available"))
        msg = f"Update available: {result['version']}" if available else result.get("message", "You are up to date.")
        return {
            "available": available,
            "version": result.get("version", self.version),
            "message": msg,
            "notes": notes,
        }

    def download_and_prepare_update(self):
        self.ensure_paths()
        from ilaria_updater import check_update, prepare_update

        acquired = False
        restarting = False
        try:
            if os.environ.get("ILARIA_RVC_MANAGED_LAUNCHER") != "1":
                yield "0.0% | Launch via Ilaria RVC.exe to enable automatic update installation and restart.", False
                return
            self.gate.begin_update()
            acquired = True
            yield "0.0% | Checking the latest release...", False
            result = check_update(self.now_dir)
            if not result.get("available"):
                yield "0.0% | " + result.get("message", "No newer update is available."), False
                return
            for msg in prepare_update(self.now_dir, result["manifest"]):
                yield msg, False
            restarting = True
            yield f"100.0% | Restarting to install version {result['version']}...", True
        except Exception as exc:
            yield "Update stopped: " + str(exc), False
        finally:
            if acquired and not restarting:
                self.gate.cancel_update()

    def get_release_history(self) -> list[tuple[str, str]]:
        self.ensure_paths()
        from ilaria_release_history import RELEASE_HISTORY
        return list(RELEASE_HISTORY)
