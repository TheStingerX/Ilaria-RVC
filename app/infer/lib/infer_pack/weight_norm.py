"""Use modern PyTorch weight normalization with stable RVC checkpoint keys."""
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm as _weight_norm


def _legacy_keys(module, destination, prefix, local_metadata):
    for suffix, legacy in (("original0", "_g"), ("original1", "_v")):
        key = prefix + "parametrizations.weight." + suffix
        if key in destination:
            destination[prefix + "weight" + legacy] = destination.pop(key)


def weight_norm(module, name="weight", dim=0):
    module = _weight_norm(module, name=name, dim=dim)
    # PyTorch's load hook already accepts the legacy keys. Keep writing them
    # so existing checkpoints, EMA snapshots and inference tools agree.
    register = getattr(module, "register_state_dict_post_hook", module._register_state_dict_hook)
    module._ilaria_weight_state_hook = register(_legacy_keys)
    return module


def remove_weight_norm(module):
    if parametrize.is_parametrized(module, "weight"):
        module._ilaria_weight_state_hook.remove()
        del module._ilaria_weight_state_hook
        parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)


def prepare_weight_norm_for_script(module):
    for child in tuple(module.modules()):
        if hasattr(child, "_ilaria_weight_state_hook"):
            remove_weight_norm(child)
    return module
