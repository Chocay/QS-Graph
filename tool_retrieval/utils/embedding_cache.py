"""
EmbeddingCache — 基于 ChromaDB 的嵌入向量缓存

按 {data_name}_{model_tag} 分 collection，用内容哈希做 key，
支持批量读写，用于缓存文档嵌入和 query-shot 嵌入。
"""

from pathlib import Path

import chromadb
import numpy as np

from tool_retrieval.config import exconfig

# ChromaDB collection 名称中允许的字符：字母、数字、连字符、下划线、点
# 长度限制 3-63 字符，必须以字母或数字开头/结尾
_COLLECTION_MAX_LEN = 63


def _sanitize_collection_name(name: str) -> str:
    """将任意字符串转为合法的 ChromaDB collection 名称"""
    # 只保留合法字符
    sanitized = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in name)
    # 确保以字母或数字开头/结尾
    sanitized = sanitized.strip("_-.")
    if not sanitized:
        sanitized = "default"
    # 截断到最大长度
    return sanitized[:_COLLECTION_MAX_LEN]


class EmbeddingCache:
    """基于 ChromaDB 的嵌入向量缓存，惰性初始化客户端"""

    def __init__(self, persist_dir: Path | None = None):
        self._persist_dir = persist_dir or (exconfig.cache_dir / "chroma")
        self._client: chromadb.ClientAPI | None = None

    @property
    def client(self) -> chromadb.ClientAPI:
        if self._client is None:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        return self._client

    def get_collection(self, data_name: str, model_tag: str) -> chromadb.Collection:
        """获取或创建一个 collection，命名规则: {family}.{model_tag}

        data_name 中的 '.' 前部分作为家族名（如 toolbench.g1 → toolbench），
        同一家族的不同子集共享同一个 collection，通过 metadata 中的 data_name 区分。
        """
        family = data_name.split(".")[0] or data_name
        name = _sanitize_collection_name(f"{family}.{model_tag}")
        return self.client.get_or_create_collection(name)

    # ChromaDB 单次操作上限
    _MAX_BATCH = 5000

    def batch_get(
        self,
        collection: chromadb.Collection,
        content_hashes: list[str],
    ) -> dict[str, np.ndarray]:
        """批量获取缓存的嵌入向量，返回 {content_hash: embedding}

        不存在的 hash 会被跳过（不报错）。自动分批处理超过上限的请求。
        """
        if not content_hashes:
            return {}

        result: dict[str, np.ndarray] = {}

        for start in range(0, len(content_hashes), self._MAX_BATCH):
            batch = content_hashes[start : start + self._MAX_BATCH]
            resp = collection.get(ids=batch, include=["embeddings"])

            if resp["ids"]:
                result.update(
                    {
                        hid: np.array(emb, dtype=np.float32)
                        for hid, emb in zip(resp["ids"], resp["embeddings"])
                    }
                )

        return result

    def batch_put(
        self,
        collection: chromadb.Collection,
        content_hashes: list[str],
        embeddings: np.ndarray,
        docids: list[str] | None = None,
        data_name: str | None = None,
    ) -> None:
        """批量写入嵌入向量到缓存，自动分批处理超过上限的请求。

        Parameters
        ----------
        content_hashes : 每条内容的哈希，作为 collection 中的 id
        embeddings : shape (n, dim) 的嵌入矩阵
        docids : 可选，存入 metadata 方便调试
        data_name : 可选，存入 metadata 用于按子集过滤/删除
        """
        if not content_hashes:
            return

        # 构建 metadata
        base_meta: dict = {}
        if data_name:
            base_meta["data_name"] = data_name

        if docids:
            metadatas = [{**base_meta, "docid": did} for did in docids]
        elif base_meta:
            metadatas = [base_meta] * len(content_hashes)
        else:
            metadatas = None

        for start in range(0, len(content_hashes), self._MAX_BATCH):
            end = start + self._MAX_BATCH
            batch_kwargs = {
                "ids": content_hashes[start:end],
                "embeddings": embeddings[start:end].tolist(),
            }
            if metadatas:
                batch_kwargs["metadatas"] = metadatas[start:end]
            collection.upsert(**batch_kwargs)

    def list_collections(self) -> list[dict]:
        """列出所有 collection，按 data_name 分组统计条目数（分批读取）。"""
        result = []
        for col in self.client.list_collections():
            count = col.count()
            data_names: dict[str, int] = {}
            key_prefixes: dict[str, int] = {}

            if count > 0:
                # 分批拉取 metadata，避免超过 SQLite 变量限制
                for start in range(0, count, self._MAX_BATCH):
                    resp = col.get(
                        limit=self._MAX_BATCH,
                        offset=start,
                        include=["metadatas"],
                    )
                    for kid, meta in zip(resp.get("ids", []), resp.get("metadatas", [])):
                        dn = (meta or {}).get("data_name", "unknown")
                        data_names[dn] = data_names.get(dn, 0) + 1
                        prefix = kid.split(":")[0] if ":" in kid else "_other"
                        key_prefixes[prefix] = key_prefixes.get(prefix, 0) + 1

            result.append({
                "name": col.name,
                "count": count,
                "data_names": data_names,
                "key_prefixes": key_prefixes,
            })
        return result

    def delete_by_data_name(self, collection: chromadb.Collection, data_name: str) -> int:
        """删除指定 collection 中某个 data_name 的所有条目，返回删除数量。"""
        resp = collection.get(
            where={"data_name": data_name},
            include=[],
        )
        ids = resp.get("ids", [])
        if not ids:
            return 0

        for start in range(0, len(ids), self._MAX_BATCH):
            collection.delete(ids=ids[start : start + self._MAX_BATCH])

        return len(ids)

    def delete_collection(self, name: str) -> None:
        """按名称删除整个 collection。"""
        self.client.delete_collection(name)


# 全局单例，惰性初始化
_cache_instance: EmbeddingCache | None = None


def get_embedding_cache() -> EmbeddingCache:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = EmbeddingCache()
    return _cache_instance


if __name__ == "__main__":
    import sys

    cache = get_embedding_cache()

    if len(sys.argv) < 2 or sys.argv[1] == "list":
        collections = cache.list_collections()
        if not collections:
            print("No collections found.")
        else:
            for c in collections:
                print(f"\n📦 {c['name']}  ({c['count']} items)")
                if c["data_names"]:
                    for dn, cnt in c["data_names"].items():
                        print(f"   {dn}: {cnt}")
                if c["key_prefixes"]:
                    prefix_str = ", ".join(f"{k}:{v}" for k, v in c["key_prefixes"].items())
                    print(f"   keys: {prefix_str}")

    elif sys.argv[1] == "delete" and len(sys.argv) >= 3:
        name = sys.argv[2]
        if len(sys.argv) >= 4:
            # 删除 collection 中某个 data_name 的条目
            data_name = sys.argv[3]
            col = cache.client.get_collection(name)
            n = cache.delete_by_data_name(col, data_name)
            print(f"Deleted {n} items with data_name='{data_name}' from '{name}'.")
        else:
            confirm = input(f"Delete entire collection '{name}'? [y/N] ").strip().lower()
            if confirm == "y":
                cache.delete_collection(name)
                print(f"Deleted '{name}'.")
            else:
                print("Cancelled.")

    else:
        print("Usage:")
        print("  python -m utils.embedding_cache list                    # 列出所有 collection")
        print("  python -m utils.embedding_cache delete <collection>     # 删除整个 collection")
        print("  python -m utils.embedding_cache delete <collection> <data_name>  # 按子集删除")
