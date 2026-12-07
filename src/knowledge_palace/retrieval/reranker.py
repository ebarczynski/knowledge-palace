"""Optional Stage-2 cross-encoder reranker.

Bi-encoder cosine similarity compresses query and passage independently, leaving
a narrow margin between in-domain answers and out-of-library negatives. A local
cross-encoder scores ``(query, title + passage)`` pairs jointly over the top
Stage-1 candidates, improving both ranking precision and refusal separation
without modifying stored embeddings.
"""

from __future__ import annotations

import asyncio
import logging
import platform
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import RerankerConfig
    from ..search.engine import SearchResult

logger = logging.getLogger(__name__)


def _preferred_onnx_file(model_dir: Path) -> str | None:
    """Pick the fastest available ONNX graph shipped inside ``model_dir``."""
    machine = platform.machine().lower()
    candidates: list[str] = []
    if machine in ("arm64", "aarch64"):
        candidates.append("onnx/model_qint8_arm64.onnx")
    candidates.extend(["onnx/model_O3.onnx", "onnx/model.onnx"])
    for rel in candidates:
        if (model_dir / rel).is_file():
            return rel
    return None


class CrossEncoderReranker:
    """Lazy-loaded local cross-encoder powered by ``sentence-transformers``."""

    def __init__(self, config: RerankerConfig):
        self.config = config
        self._model = None
        self._backend: str | None = None
        self._loading: asyncio.Lock | None = None

    @property
    def backend(self) -> str | None:
        return self._backend

    async def load(self) -> None:
        """Load the cross-encoder model in a worker thread (shared across callers)."""
        if self._model is not None:
            return
        if self._loading is None:
            self._loading = asyncio.Lock()
        async with self._loading:
            if self._model is None:
                await asyncio.get_running_loop().run_in_executor(None, self._load_model)

    def _local_model_path(self) -> str:
        path = Path(self.config.model).expanduser()
        if path.is_dir():
            return str(path)
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
        return snapshot_download(self.config.model)

    def _load_model(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import CrossEncoder

        model_path = self._local_model_path()
        onnx_file = _preferred_onnx_file(Path(model_path)) if self.config.device == "cpu" else None
        if onnx_file is not None:
            try:
                logger.info("Loading reranker model: %s (ONNX %s)", self.config.model, onnx_file)
                self._model = CrossEncoder(
                    model_path,
                    device="cpu",
                    backend="onnx",
                    model_kwargs={"provider": "CPUExecutionProvider", "file_name": onnx_file},
                )
                self._backend = f"onnx:{onnx_file}"
                return self._model
            except Exception as exc:  # noqa: BLE001 - fall back to PyTorch
                logger.warning("ONNX reranker unavailable (%s); falling back to PyTorch", exc)

        import torch

        model_kwargs: dict[str, object] = {}
        if self.config.device in ("mps", "cuda"):
            model_kwargs["dtype"] = torch.float16
        logger.info(
            "Loading reranker model: %s (PyTorch device=%s%s)",
            self.config.model,
            self.config.device,
            " fp16" if model_kwargs else "",
        )
        self._model = CrossEncoder(
            model_path,
            device=self.config.device,
            model_kwargs=model_kwargs or None,
        )
        self._backend = f"pytorch:{self.config.device}"
        return self._model

    def _predict_sync(self, pairs: list[tuple[str, str]]) -> list[float]:
        model = self._model
        if model is None:
            raise RuntimeError("Reranker model not loaded")
        scores = model.predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]

    async def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        limit: int,
    ) -> list[SearchResult]:
        """Score ``results`` jointly with ``query``, gate by ``min_score``, and return top ``limit``."""
        if not results:
            return []

        await self.load()
        pairs = [
            (query, f"{r.title}\n{r.content}" if r.title else r.content)
            for r in results
        ]
        scores = await asyncio.get_running_loop().run_in_executor(None, self._predict_sync, pairs)

        scored: list[tuple[float, SearchResult]] = []
        floor = self.config.min_score
        for score, item in zip(scores, results, strict=True):
            if floor is not None and score < floor:
                continue
            item.score = score
            scored.append((score, item))

        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [item for _, item in scored[:limit]]


__all__ = ["CrossEncoderReranker"]
