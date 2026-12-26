"""
模型池 — SentenceTransformer 模型的共享单例管理

所有检索器通过 get_encoder() 获取模型，同一 model_name + device 只加载一次，
常驻显存直到显式释放。

用法::

    from tool_retrieval.retriever.model_pool import get_encoder, release_encoder, release_all

    # 获取（首次调用加载，后续返回缓存）
    model = get_encoder("Qwen/Qwen3-Embedding-0.6B", device="cuda:1")

    # 释放（按 model_name 查找，不需要指定 device）
    release_encoder("Qwen/Qwen3-Embedding-0.6B")

    # 释放全部
    release_all()
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

# 内部缓存
_pool: dict[tuple[str, str, str | None, int | None], SentenceTransformer] = {}
_lock = threading.Lock()


def get_encoder(
    model_name: str,
    device: str = "cuda",
    auto_gpu: bool = True,
    *,
    model_identity: str | None = None,
    max_seq_length: int | None = None,
    model_path: str | None = None,
) -> SentenceTransformer:
    """获取 SentenceTransformer 模型（缓存命中则直接返回）

    当 auto_gpu=True 时，会优先复用池中已有的同名模型（无论在哪张卡），
    避免同一模型在多张卡上重复加载。
    """
    if model_identity is None:
        with _lock:
            cached = _find_cached_model(model_name)
            if cached is not None:
                return cached

    # 解析实际 device
    if auto_gpu and device in ("cuda", "cuda:0"):
        device = _resolve_auto_gpu(fallback=device)

    key = (model_name, device, model_identity, max_seq_length)
    with _lock:
        cached = _pool.get(key)
        if cached is not None:
            return cached

    # 首次加载（不在锁内，避免阻塞其他线程）
    from sentence_transformers import SentenceTransformer

    print(f"[ModelPool] Loading model: {model_name} on {device}")
    model = SentenceTransformer(
        model_path or model_name,
        device=device,
        trust_remote_code=True,
        # model_kwargs={"torch_dtype": "float16"},
    )
    if max_seq_length is not None:
        model.max_seq_length = min(max_seq_length, model.get_max_seq_length())

    with _lock:
        cached = _pool.get(key) if model_identity is not None else _find_cached_model(model_name)
        if cached is not None:
            del model
            return cached
        _pool[key] = model

    return model


def _find_cached_model(model_name: str) -> SentenceTransformer | None:
    """在池中查找已有的同名模型（忽略 device），找到则打印复用日志并返回。

    必须在 _lock 内调用。
    """
    for (name, dev, identity, _), model in _pool.items():
        if name == model_name and identity is None:
            print(f"[ModelPool] Reuse cached model: {model_name} on {dev}")
            return model
    return None


def release_encoder(model_name: str) -> None:
    """释放指定模型并清理 GPU 显存"""
    with _lock:
        keys = [key for key in _pool if key[0] == model_name]
        for key in keys:
            del _pool[key]
        if keys:
            _try_empty_cache()
            print(f"[ModelPool] Released: {model_name}")
            return

    print(f"[ModelPool] Not found: {model_name}")


def release_all() -> None:
    """释放所有缓存的模型"""
    with _lock:
        keys = list(_pool.keys())
        for key in keys:
            del _pool[key]
        _pool.clear()

    _try_empty_cache()
    print(f"[ModelPool] Released all models ({len(keys)} entries)")


def list_cached() -> None:
    """打印当前缓存的模型"""
    with _lock:
        if not _pool:
            print("[ModelPool] No cached models")
            return
        print(f"[ModelPool] Cached models ({len(_pool)}):")
        for (name, device, _, _), model in _pool.items():
            # 尝试获取模型所在的 device
            try:
                dev = next(model.parameters()).device
                dtype = next(model.parameters()).dtype
                print(f"  - {name} on {dev} ({dtype})")
            except Exception:
                print(f"  - {name} on {device}")


def _resolve_auto_gpu(fallback: str) -> str:
    """自动选择空闲 GPU"""
    try:
        from tool_retrieval.utils.gpu import auto_select_device

        return auto_select_device(fallback=fallback, verbose=True)
    except Exception as e:
        print(f"[ModelPool] Auto GPU select failed ({e}), using {fallback}")
        return fallback


def _try_empty_cache():
    """尝试清理 PyTorch CUDA 缓存"""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception:
        pass
