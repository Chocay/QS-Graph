from importlib.metadata import version
from inspect import getsource
import os
from pathlib import Path
import platform

from huggingface_hub import snapshot_download

from tool_retrieval.utils.array_cache import artifact_digest, cache_key


def resolve_model(model_name: str) -> Path:
    local = Path(model_name).expanduser()
    if local.is_dir():
        return local.resolve()
    return Path(snapshot_download(
        model_name,
        ignore_patterns=["onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot"],
    ))


def encoder_identity(model: Path, model_name: str, max_seq_length: int, batch_size: int,
                     device: str, preprocess, encode) -> str:
    artifacts = [
        (str(path.relative_to(model)), artifact_digest(path))
        for path in sorted(model.rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(model).parts
    ]
    return cache_key(
        "encoder-v1", model_name, artifacts, max_seq_length, batch_size,
        compute_identity(device),
        [version(package) for package in ("sentence-transformers", "transformers", "tokenizers")],
        getsource(preprocess), getsource(encode),
    )


def compute_identity(device: str | None) -> tuple:
    import torch

    cuda = torch.device(device) if device is not None else None
    if cuda is not None and cuda.type == "cuda":
        hardware = (torch.cuda.get_device_name(cuda), torch.cuda.get_device_capability(cuda))
    else:
        hardware = (platform.machine(), platform.processor())
    return (
        hardware, torch.__version__, torch.version.cuda, torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32, torch.are_deterministic_algorithms_enabled(),
        tuple(os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")),
    )
