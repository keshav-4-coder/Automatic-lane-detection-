"""Check a PyTorch checkpoint and load old-format files safely.

PyTorch 2.6+ refuses old (non-zip) checkpoints in its safe mode. The usual advice,
weights_only=False, can run code hidden in the file. This module reads the old
format with an unpickler that only accepts tensor data, then re-saves it in the
current format.

Fix the file permanently (keeps a .bak copy of the original):
    python src/inference/checkpoint.py models/best_model_v2_safe.pth
"""
import os
import pickle
import shutil
import sys
import tempfile
import types
import zipfile

import torch


class CheckpointError(Exception):
    """The checkpoint cannot be used. The message says why and what to do."""


_ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch.nn.parameter", "Parameter"),
    ("torch", "Size"),
}
_STORAGES = {
    f"{kind}Storage"
    for kind in ("Float", "Double", "Half", "BFloat16", "Long", "Int", "Short", "Char", "Byte", "Bool")
}


class _TensorOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED or (module == "torch" and name in _STORAGES):
            return super().find_class(module, name)
        raise CheckpointError(
            f"The model file contains '{module}.{name}', which is not plain weight data. "
            "It was not loaded, because it could run code on your computer."
        )


def _tensor_only_load(file, **kwargs):
    return _TensorOnlyUnpickler(file, **kwargs).load()


_safe_pickle = types.ModuleType("safe_pickle")
_safe_pickle.Unpickler = _TensorOnlyUnpickler
_safe_pickle.load = _tensor_only_load


def inspect_checkpoint(path):
    """Return 'ok' or 'old_format', or raise CheckpointError."""
    if not os.path.isfile(path):
        raise CheckpointError(f"There is no model file at {path}.")
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(200)
    if head.startswith(b"version https://git-lfs"):
        raise CheckpointError(
            f"{path} is a {size}-byte Git LFS placeholder, not the real model. GitHub's "
            "'Download ZIP' often leaves these behind. Clone the original repository with "
            "git-lfs installed, or open the file on GitHub and use its Download button."
        )
    if size == 0 or head.lstrip()[:1] == b"<":
        raise CheckpointError(f"{path} is empty or a web page, not a model. Download it again.")
    if zipfile.is_zipfile(path):
        return "ok"
    if head.startswith(b"PK"):
        raise CheckpointError(f"{path} is incomplete. The download was cut off, so download it again.")
    return "old_format"


def load_old_format(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_safe_pickle)
    except CheckpointError:
        raise
    except Exception as error:
        raise CheckpointError(f"{path} is damaged or is not a PyTorch model ({error}).") from error


def usable_checkpoint(path):
    """Return a path that torch.load accepts, converting to a temporary copy if needed."""
    if inspect_checkpoint(path) == "ok":
        return path
    weights = load_old_format(path)
    handle, converted = tempfile.mkstemp(suffix=".pth")
    os.close(handle)
    torch.save(weights, converted)
    return converted


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "models/best_model_v2_safe.pth"
    try:
        if inspect_checkpoint(path) == "ok":
            print(f"{path} is already in the current format. Nothing to fix.")
            return
        weights = load_old_format(path)
    except CheckpointError as error:
        sys.exit(f"Problem: {error}")
    temporary = path + ".new"
    torch.save(weights, temporary)
    shutil.copy2(path, path + ".bak")
    os.replace(temporary, path)
    print(f"Fixed {path}. The original is saved as {path}.bak")


if __name__ == "__main__":
    main()
