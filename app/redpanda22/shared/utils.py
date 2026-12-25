import collections
import csv
import functools
import importlib.metadata
import inspect
import os
import shutil
import sys
import tempfile
import soxr
import librosa
import soundfile as sf
import numpy as np
import re
import unicodedata
from torch import nn

import logging
import warnings

from shared.file_hash import cached_sha256, sha256 as _sha256

# Remove this to see warnings about transformers models
warnings.filterwarnings("ignore")

logging.getLogger("fairseq").setLevel(logging.ERROR)
logging.getLogger("faiss.loader").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

now_dir = os.getcwd()
sys.path.append(now_dir)


def _top_level_names(distribution):
    declared = (distribution.read_text("top_level.txt") or "").split()
    if declared:
        return declared
    record = distribution.read_text("RECORD")
    if record is None:
        return importlib.metadata._top_level_inferred(distribution)
    names = set()
    for row in csv.reader(record.splitlines()):
        if row:
            parts = importlib.metadata.PackagePath(row[0]).parts
            names.add(parts[0] if len(parts) > 1 else inspect.getmodulename(row[0]) or row[0])
    return [name for name in names if "." not in name]


def packages_distributions():
    mapping = collections.defaultdict(list)
    for distribution in importlib.metadata.distributions():
        for name in _top_level_names(distribution):
            mapping[name].append(distribution.metadata["Name"])
    return dict(mapping)


importlib.metadata.packages_distributions = packages_distributions


@functools.cache
def hubert_model_class():
    from transformers import HubertModel

    logging.getLogger("transformers").setLevel(logging.ERROR)

    class HubertModelWithFinalProj(HubertModel):
        def __init__(self, config):
            super().__init__(config)
            self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)

    return HubertModelWithFinalProj


def get_embedding_metadata(embedder_model, version="v2"):
    if embedder_model not in {"contentvec", "spin-v2"}:
        raise ValueError(f"Unsupported embedder model: {embedder_model}")
    if version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported RVC version: {version}")
    if version == "v1" and embedder_model != "contentvec":
        raise ValueError("RVC v1 requires the ContentVec embedder.")
    if version == "v1":
        return {
            "embedder_model": embedder_model,
            "version": version,
            "feature_dim": 256,
            "feature_output": "hidden_states[9]+final_proj",
            "feature_fingerprint": "contentvec-v1-hidden9-final-proj",
        }
    return {
        "embedder_model": embedder_model,
        "version": version,
        "feature_dim": 768,
        "feature_output": "last_hidden_state",
        "feature_fingerprint": embedder_model,
    }


def load_audio_16k(file):
    try:
        audio, sr = sf.read(file, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        if sr != 16000:
            audio = soxr.resample(audio, sr, 16000, quality="HQ")
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)


def load_audio(file, sample_rate):
    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        audio, sr = sf.read(file)
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)
        if sr != sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq"
            )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return audio.flatten()


def load_audio_infer(
    file,
    sample_rate,
):
    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        if not os.path.isfile(file):
            raise FileNotFoundError(f"File not found: {file}")
        audio, sr = sf.read(file)
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)
        if sr != sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq"
            )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")
    return np.array(audio).flatten()


def format_title(title):
    formatted_title = unicodedata.normalize("NFC", title)
    formatted_title = re.sub(r"[\u2500-\u257F]+", "", formatted_title)
    formatted_title = re.sub(r"[^\w\s.-]", "", formatted_title, flags=re.UNICODE)
    formatted_title = re.sub(r"\s+", "_", formatted_title)
    return formatted_title


CONTENTVEC_SHA256 = "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e"
CONTENTVEC_CONFIG_SHA256 = "2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b"
V1_FEATURE_LAYER = 9


def _file_sha256(file_path):
    return cached_sha256(file_path)


def extract_embedding_features(model, source, version):
    if version == "v1":
        output = model(
            source,
            output_hidden_states=True,
            return_dict=True,
        )
        return model.final_proj(output.hidden_states[V1_FEATURE_LAYER])
    if version == "v2":
        return model(
            source,
            output_hidden_states=False,
            return_dict=True,
        ).last_hidden_state
    raise ValueError(f"Unsupported RVC version: {version}")


def extract_embedding_features_batch(
    model,
    audios,
    version,
    device,
    max_batch_size=32,
    max_batch_samples=16000 * 64,
):
    """
    Batched FP32 embedding extraction mathematically equivalent to calling
    `extract_embedding_features` on each clip independently.

    Waveforms are normalized individually when required and grouped by exact
    length through `feature_extractor` so `feat_extract_norm='group'` never sees
    padding zeros, then the Transformer encoder runs batched with a boolean
    attention mask.
    """
    import torch

    if not audios:
        return []
    if version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported RVC version: {version}")

    normalize = bool(getattr(model, "audio_requires_normalization", False))
    prepared = []
    for audio in audios:
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        if normalize:
            wav = torch.nn.functional.layer_norm(wav, wav.shape)
        prepared.append(wav)

    can_split_encoder = (
        hasattr(model, "feature_extractor")
        and hasattr(model, "feature_projection")
        and hasattr(model, "encoder")
    )

    # Sort by waveform length so padded batches have minimal length spread.
    order = sorted(range(len(prepared)), key=lambda idx: prepared[idx].shape[0])
    outputs = [None] * len(prepared)

    with torch.no_grad():
        pos = 0
        while pos < len(order):
            batch_indices = []
            max_len = 0
            while pos < len(order) and len(batch_indices) < max_batch_size:
                idx = order[pos]
                cand_len = prepared[idx].shape[0]
                next_max = max(max_len, cand_len)
                if batch_indices and next_max * (len(batch_indices) + 1) > max_batch_samples:
                    break
                batch_indices.append(idx)
                max_len = next_max
                pos += 1

            sub_wavs = [prepared[i] for i in batch_indices]
            same_length = all(w.shape[0] == sub_wavs[0].shape[0] for w in sub_wavs)

            if same_length:
                batch_tensor = torch.stack(sub_wavs, dim=0).to(device=device, dtype=torch.float32)
                result = extract_embedding_features(model, batch_tensor, version)
                result_np = result.float().cpu().numpy()
                for j, orig_idx in enumerate(batch_indices):
                    outputs[orig_idx] = result_np[j].copy()
            elif can_split_encoder:
                by_len = {}
                for j, wav in enumerate(sub_wavs):
                    by_len.setdefault(wav.shape[0], []).append((j, wav))

                cnn_feats = [None] * len(sub_wavs)
                feat_lens = [0] * len(sub_wavs)
                for _, group in by_len.items():
                    sub_tensor = torch.stack([w for _, w in group], dim=0).to(
                        device=device, dtype=torch.float32
                    )
                    extracted = model.feature_extractor(sub_tensor).transpose(1, 2)
                    t_len = extracted.shape[1]
                    for k, (j, _) in enumerate(group):
                        cnn_feats[j] = extracted[k]
                        feat_lens[j] = t_len

                t_max = max(feat_lens)
                feat_dim = cnn_feats[0].shape[-1]
                padded = torch.zeros(
                    (len(sub_wavs), t_max, feat_dim),
                    device=device,
                    dtype=cnn_feats[0].dtype,
                )
                any_padded = any(t < t_max for t in feat_lens)
                attention_mask = (
                    torch.zeros((len(sub_wavs), t_max), device=device, dtype=torch.bool)
                    if any_padded
                    else None
                )
                for j, feat in enumerate(cnn_feats):
                    t_len = feat_lens[j]
                    padded[j, :t_len] = feat
                    if attention_mask is not None:
                        attention_mask[j, :t_len] = True

                hidden_states = model.feature_projection(padded)
                if isinstance(hidden_states, tuple):
                    hidden_states = hidden_states[0]

                encoder_outputs = model.encoder(
                    hidden_states,
                    attention_mask=attention_mask,
                    output_hidden_states=(version == "v1"),
                    return_dict=True,
                )
                if version == "v1":
                    result = model.final_proj(encoder_outputs.hidden_states[V1_FEATURE_LAYER])
                else:
                    result = encoder_outputs.last_hidden_state
                result_np = result.float().cpu().numpy()
                for j, orig_idx in enumerate(batch_indices):
                    outputs[orig_idx] = result_np[j, : feat_lens[j]].copy()
            else:
                for orig_idx, wav in zip(batch_indices, sub_wavs):
                    tensor = wav.to(device=device, dtype=torch.float32).view(1, -1)
                    result = extract_embedding_features(model, tensor, version)
                    outputs[orig_idx] = result.squeeze(0).float().cpu().numpy()

    return outputs


def ensure_embedding_files(embedder_model, version="v2"):
    get_embedding_metadata(embedder_model, version)
    folder = os.path.join(now_dir, "models", "embedders", embedder_model)
    for f in ("config.json", "pytorch_model.bin"):
        if not os.path.isfile(os.path.join(folder, f)):
            raise FileNotFoundError(f"Missing verified {embedder_model} asset: {f}")
    return folder, None


def load_embedding(embedder_model, version="v2"):
    models = hubert_model_class().from_pretrained(
        ensure_embedding_files(embedder_model, version)[0],
        weights_only=True, local_files_only=True)
    models.audio_requires_normalization = False
    metadata = get_embedding_metadata(embedder_model, version)
    models.feature_dim = metadata["feature_dim"]
    models.feature_output = metadata["feature_output"]
    models.feature_fingerprint = metadata["feature_fingerprint"]
    return models
