import os
import glob
import torch
import numpy as np
import soundfile as sf
from collections import OrderedDict
import matplotlib.pyplot as plt

MATPLOTLIB_FLAG = False


def replace_keys_in_dict(d, old_key_part, new_key_part):
    """
    Recursively replace parts of the keys in a dictionary.

    Args:
        d (dict or OrderedDict): The dictionary to update.
        old_key_part (str): The part of the key to replace.
        new_key_part (str): The new part of the key.
    """
    updated_dict = OrderedDict() if isinstance(d, OrderedDict) else {}
    for key, value in d.items():
        new_key = (
            key.replace(old_key_part, new_key_part) if isinstance(key, str) else key
        )
        updated_dict[new_key] = (
            replace_keys_in_dict(value, old_key_part, new_key_part)
            if isinstance(value, dict)
            else value
        )
    return updated_dict


def _legacy_two_group_params(model):
    """Return parameters in the historical (kernels, other) 2-group checkpoint order."""
    embedding_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
    }
    kernels, other = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            id(param) in embedding_ids
            or param.ndim <= 1
            or name.endswith((".bias", ".original1", ".weight_v"))
        ):
            other.append(param)
        else:
            kernels.append(param)
    return [params for params in (kernels, other) if params]


def _migrate_optimizer_groups(saved_groups, current_groups, old_state, param_to_old_id, overrides):
    """Re-index saved per-parameter Adam states into current_groups preserving group settings."""
    new_groups = []
    new_state = {}
    next_id = 0
    template = saved_groups[0]
    for current_group in current_groups:
        group_ids = []
        for param in current_group["params"]:
            old_id = param_to_old_id[id(param)]
            group_ids.append(next_id)
            if old_id in old_state:
                new_state[next_id] = old_state[old_id]
            next_id += 1
        merged = dict(template, **overrides)
        merged["weight_decay"] = current_group.get(
            "weight_decay", merged.get("weight_decay", 0.0)
        )
        if "lr_role" in current_group:
            merged["lr_role"] = current_group["lr_role"]
        else:
            merged.pop("lr_role", None)
        merged["params"] = group_ids
        new_groups.append(merged)
    return {"state": new_state, "param_groups": new_groups}


def _adapt_optimizer_state(optimizer_state, optimizer, model, reset_state=False):
    """Prepare saved optimizer state, migrating legacy 1- or 2-group checkpoints cleanly."""
    overrides = {
        key: optimizer.defaults[key]
        for key in ("fused", "foreach")
        if key in optimizer.defaults
    }
    saved_groups = optimizer_state["param_groups"]
    current_groups = optimizer.param_groups
    old_state = {} if reset_state else optimizer_state.get("state", {})

    if len(saved_groups) == len(current_groups) and [
        len(group["params"]) for group in saved_groups
    ] == [len(group["params"]) for group in current_groups]:
        adapted_groups = []
        for saved_group, current_group in zip(saved_groups, current_groups):
            merged = dict(saved_group, **overrides)
            if "lr_role" in current_group:
                merged["lr_role"] = current_group["lr_role"]
            adapted_groups.append(merged)
        return dict(optimizer_state, state=old_state, param_groups=adapted_groups)

    if len(saved_groups) == 1 and len(current_groups) > 1:
        all_params = [param for param in model.parameters() if param.requires_grad]
        saved_ids = saved_groups[0]["params"]
        if len(saved_ids) == len(all_params):
            param_to_old_id = {
                id(param): old_id for param, old_id in zip(all_params, saved_ids)
            }
            if all(
                id(param) in param_to_old_id
                for group in current_groups
                for param in group["params"]
            ):
                return _migrate_optimizer_groups(
                    saved_groups, current_groups, old_state, param_to_old_id, overrides
                )

    if len(saved_groups) == 2 and len(current_groups) > 2:
        legacy_groups = _legacy_two_group_params(model)
        if len(legacy_groups) == 2 and [len(g) for g in legacy_groups] == [
            len(g["params"]) for g in saved_groups
        ]:
            param_to_old_id = {
                id(param): old_id
                for legacy_params, saved_group in zip(legacy_groups, saved_groups)
                for param, old_id in zip(legacy_params, saved_group["params"])
            }
            if all(
                id(param) in param_to_old_id
                for group in current_groups
                for param in group["params"]
            ):
                return _migrate_optimizer_groups(
                    saved_groups, current_groups, old_state, param_to_old_id, overrides
                )

    return dict(
        optimizer_state,
        state=old_state,
        param_groups=[dict(group, **overrides) for group in saved_groups],
    )


def _extend_speaker_rows(checkpoint, target):
    """Append initialized rows to a legacy generator without moving existing IDs."""
    key = "emb_g.weight"
    saved = checkpoint["model"].get(key)
    if saved is None:
        return None
    weight = target.emb_g.weight
    if saved.shape == weight.shape:
        return None
    if saved.ndim != 2 or saved.shape[1] != weight.shape[1] or len(saved) > len(weight):
        raise ValueError(f"Incompatible speaker embedding {saved.shape} for {weight.shape}.")
    extra = weight.detach()[len(saved):].cpu()
    checkpoint["model"][key] = torch.cat((saved, extra.to(saved.dtype)))
    ema = checkpoint.get("ema")
    if ema is not None:
        previous = ema["weights"][key]
        if previous.shape != saved.shape:
            raise ValueError("Generator and EMA speaker embeddings have different shapes.")
        ema["weights"][key] = torch.cat((previous, extra.to(previous.dtype)))
    return saved.shape


def load_checkpoint(checkpoint_path, model, optimizer=None, load_opt=1, reset_state=False):
    """
    Load a checkpoint into a model and optionally the optimizer.

    Args:
        checkpoint_path (str): Path to the checkpoint file.
        model (torch.nn.Module): The model to load the checkpoint into.
        optimizer (torch.optim.Optimizer, optional): The optimizer to load the state from. Defaults to None.
        load_opt (int, optional): Whether to load the optimizer state. Defaults to 1.
        reset_state (bool, optional): Load only the optimizer's param groups, not its moments. Defaults to False.
    """
    assert os.path.isfile(
        checkpoint_path
    ), f"Checkpoint file not found: {checkpoint_path}"

    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_dict = replace_keys_in_dict(
        replace_keys_in_dict(
            checkpoint_dict, ".weight_v", ".parametrizations.weight.original1"
        ),
        ".weight_g",
        ".parametrizations.weight.original0",
    )

    target = model.module if hasattr(model, "module") else model
    saved_state_dict = checkpoint_dict["model"]
    model_keys = target.state_dict().keys()
    missing = [key for key in model_keys if key not in saved_state_dict]
    unexpected = [key for key in saved_state_dict if key not in model_keys]
    if missing or unexpected:
        raise ValueError(
            f"'{checkpoint_path}' does not match the model "
            f"(missing: {', '.join(missing[:5]) or 'none'}; "
            f"unexpected: {', '.join(unexpected[:5]) or 'none'})."
        )
    old_speaker_shape = _extend_speaker_rows(checkpoint_dict, target)
    target.load_state_dict(saved_state_dict)

    if optimizer and load_opt == 1:
        optimizer.load_state_dict(
            _adapt_optimizer_state(
                checkpoint_dict["optimizer"],
                optimizer,
                target,
                reset_state=reset_state,
            )
        )
        if old_speaker_shape is not None:
            # Resolve by parameter after legacy optimizer groups are adapted.
            # Only row-shaped buffers grow. Keep the original step counter.
            weight = target.emb_g.weight
            state = optimizer.state.get(weight, {})
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.shape == old_speaker_shape:
                    extra = value.new_zeros((len(weight) - len(value), weight.shape[1]))
                    state[key] = torch.cat((value, extra))

    return (
        model,
        optimizer,
        checkpoint_dict.get("learning_rate", 0),
        checkpoint_dict["iteration"],
        checkpoint_dict.get("scaler", {}),
        {
            key: value
            for key, value in checkpoint_dict.items()
            if key not in ("model", "optimizer", "iteration", "learning_rate", "scaler")
        },
    )


def save_checkpoint(
    model, optimizer, learning_rate, iteration, checkpoint_path, scaler, extra=None
):
    """
    Save the model and optimizer state to a checkpoint file.

    Args:
        model (torch.nn.Module): The model to save.
        optimizer (torch.optim.Optimizer): The optimizer to save the state of.
        learning_rate (float): The current learning rate.
        iteration (int): The current iteration.
        checkpoint_path (str): The path to save the checkpoint to.
    """
    state_dict = (
        model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    )
    checkpoint_data = {
        "model": state_dict,
        "iteration": iteration,
        "optimizer": optimizer.state_dict(),
        "learning_rate": learning_rate,
        "scaler": scaler.state_dict(),
        **(extra or {}),
    }

    # Create a backwards-compatible checkpoint
    torch.save(
        replace_keys_in_dict(
            replace_keys_in_dict(
                checkpoint_data, ".parametrizations.weight.original1", ".weight_v"
            ),
            ".parametrizations.weight.original0",
            ".weight_g",
        ),
        checkpoint_path,
    )


def summarize(
    writer,
    global_step,
    scalars={},
    histograms={},
    images={},
    audios={},
    audio_sample_rate=22050,
):
    """
    Log various summaries to a TensorBoard writer.

    Args:
        writer (SummaryWriter): The TensorBoard writer.
        global_step (int): The current global step.
        scalars (dict, optional): Dictionary of scalar values to log.
        histograms (dict, optional): Dictionary of histogram values to log.
        images (dict, optional): Dictionary of image values to log.
        audios (dict, optional): Dictionary of audio values to log.
        audio_sample_rate (int, optional): Sampling rate of the audio data.
    """
    for k, v in scalars.items():
        writer.add_scalar(k, v, global_step)
    for k, v in histograms.items():
        writer.add_histogram(k, v, global_step)
    for k, v in images.items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in audios.items():
        writer.add_audio(k, v, global_step, audio_sample_rate)


def latest_checkpoint_path(dir_path, regex="G_*.pth"):
    """
    Get the latest checkpoint file in a directory.

    Args:
        dir_path (str): The directory to search for checkpoints.
        regex (str, optional): The regular expression to match checkpoint files.
    """
    checkpoints = glob.glob(os.path.join(dir_path, regex))
    return max(checkpoints, key=os.path.getmtime) if checkpoints else None


def plot_spectrogram_to_numpy(spectrogram):
    """
    Convert a spectrogram to a NumPy array for visualization.

    Args:
        spectrogram (numpy.ndarray): The spectrogram to plot.
    """
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        plt.switch_backend("Agg")
        MATPLOTLIB_FLAG = True

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.xlabel("Frames")
    plt.ylabel("Channels")
    plt.tight_layout()

    fig.canvas.draw()
    buf = fig.canvas.renderer.buffer_rgba()
    w, h = fig.canvas.get_width_height()
    data = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[..., :3]

    plt.close(fig)
    return data


def load_wav_to_torch(full_path):
    """
    Load a WAV file into a PyTorch tensor.

    Args:
        full_path (str): The path to the WAV file.
    """
    data, sample_rate = sf.read(full_path, dtype="float32")
    return torch.FloatTensor(data), sample_rate


def load_filepaths_and_text(filename, split="|"):
    """
    Load filepaths and associated text from a file.

    Args:
        filename (str): The path to the file.
        split (str, optional): The delimiter used to split the lines.
    """
    with open(filename, encoding="utf-8") as f:
        return [line.strip().split(split) for line in f]


class HParams:
    """
    A class for storing and accessing hyperparameters.
    """

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            self[k] = HParams(**v) if isinstance(v, dict) else v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return repr(self.__dict__)
