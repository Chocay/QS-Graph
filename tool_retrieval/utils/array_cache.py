import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import shutil
import tempfile

import numpy as np


def cache_key(*inputs) -> str:
    payload = json.dumps(inputs, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_digest(path: Path) -> str:
    stat = path.stat()
    return _artifact_digest(path.resolve(), stat.st_dev, stat.st_ino, stat.st_size,
                            stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=512)
def _artifact_digest(path, device, inode, size, modified, changed):
    return file_digest(path)


class ArrayCache:
    def __init__(self, directory: Path):
        self.directory = directory

    def load(self, stage: str, key: str, names: tuple[str, ...]):
        entry = self.directory / stage / key
        try:
            manifest = json.loads((entry / "manifest.json").read_text())
            if manifest["key"] != key or set(manifest["arrays"]) != set(names):
                raise ValueError("cache metadata mismatch")
            generation = manifest["generation"]
            if not isinstance(generation, str) or not generation.startswith("arrays-") or Path(generation).name != generation:
                raise ValueError("cache generation mismatch")
            directory = entry / generation
            arrays = {}
            for name in names:
                metadata = manifest["arrays"][name]
                path = directory / f"{name}.npy"
                if artifact_digest(path) != metadata["sha256"]:
                    raise ValueError(f"{name} checksum mismatch")
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if list(array.shape) != metadata["shape"] or array.dtype.str != metadata["dtype"]:
                    raise ValueError(f"{name} shape or dtype mismatch")
                arrays[name] = array
        except FileNotFoundError:
            return None
        except (OSError, TypeError, KeyError, ValueError, EOFError) as error:
            print(f"[QS-Graph cache] {stage}: rebuilding ({error})")
            return None
        print(f"[QS-Graph cache] {stage}: hit")
        return arrays

    def save(self, stage: str, key: str, arrays: dict[str, np.ndarray]) -> None:
        entry = self.directory / stage / key
        generation = None
        try:
            entry.mkdir(parents=True, exist_ok=True)
            generation = Path(tempfile.mkdtemp(prefix="arrays-", dir=entry))
            metadata = {}
            for name, array in arrays.items():
                path = generation / f"{name}.npy"
                np.save(path, array, allow_pickle=False)
                metadata[name] = {
                    "shape": list(array.shape),
                    "dtype": array.dtype.str,
                    "sha256": artifact_digest(path),
                }
            manifest = {"key": key, "generation": generation.name, "arrays": metadata}
            temporary = generation / "manifest.json"
            temporary.write_text(json.dumps(manifest))
            os.replace(temporary, entry / "manifest.json")
        except OSError as error:
            if generation is not None:
                shutil.rmtree(generation, ignore_errors=True)
            print(f"[QS-Graph cache] {stage}: could not save ({error})")

    def get_or_build(self, stage, key, names, build):
        arrays = self.load(stage, key, names)
        if arrays is None:
            print(f"[QS-Graph cache] {stage}: miss")
            arrays = build()
            if arrays is not None:
                self.save(stage, key, arrays)
        return arrays
