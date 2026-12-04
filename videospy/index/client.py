import base64
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from openai import OpenAI
from openai.types.create_embedding_response import CreateEmbeddingResponse
from PIL import Image


EMBEDDING_DIM = 2048
FRAME_MAX_SIDE = 768


def resolve_local_model_path(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("tools.semantic_search.model_local_path must be a model directory or null.")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Local embedding model directory does not exist: {path}")
    return str(path)


class EmbeddingClient:
    """WeMM embeddings from a local SentenceTransformer or a vLLM service."""

    def __init__(self, config: dict, model_local_path=None):
        self.local_model = None
        self._inference_lock = Lock()
        model_path = resolve_local_model_path(model_local_path)
        if model_path is not None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise ImportError(
                    "Local embeddings require optional dependencies: "
                    "pip install -e '.[local-embedding]'"
                ) from error
            self.local_model = SentenceTransformer(
                model_path, trust_remote_code=True, local_files_only=True,
            )
            return
        if not config.get("api_base"):
            raise ValueError("tools.semantic_search.model.api_base must be configured.")
        self.model = config["model_name"]
        self.client = OpenAI(
            base_url=config["api_base"],
            api_key=config.get("api_key") or "EMPTY",
            timeout=config.get("timeout", 120),
            max_retries=config.get("max_retries", 3),
        )

    def _embed(self, content: list[dict]) -> np.ndarray:
        if self.local_model is not None:
            # A conversation is one input; wrap it in a batch to keep shape (1, D).
            # WeMM mutates inference state (including rope_deltas) during encoding.
            with self._inference_lock:
                vectors = self.local_model.encode_document(
                    [[{"role": "user", "content": content}]],
                    convert_to_numpy=True, show_progress_bar=False,
                )
            return self._validate_vector(vectors[0])
        response = self.client.post(
            "/embeddings",
            cast_to=CreateEmbeddingResponse,
            body={
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
                "encoding_format": "float",
                "add_special_tokens": False,
            },
        )
        if len(response.data) != 1:
            raise ValueError("Embedding service must return exactly one vector per request.")
        return self._validate_vector(response.data[0].embedding)

    @staticmethod
    def _validate_vector(values) -> np.ndarray:
        vector = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(vector.astype(np.float64)))
        if vector.shape != (EMBEDDING_DIM,) or not np.isfinite(vector).all() or norm == 0:
            raise ValueError(
                f"Expected a finite, nonzero {EMBEDDING_DIM}-dimensional embedding; "
                f"got shape={vector.shape}, nonfinite={int((~np.isfinite(vector)).sum())}, norm={norm}."
            )
        # Normalize in float64 so finite large values cannot overflow NanoVectorDB's norm.
        return (vector.astype(np.float64) / norm).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if self.local_model is not None:
            with self._inference_lock:
                vectors = self.local_model.encode_query(
                    [query], convert_to_numpy=True, show_progress_bar=False,
                )
            return self._validate_vector(vectors[0])
        return self._embed([{"type": "text", "text": query}])

    def embed_clip(self, frames, timestamps, subtitles, start_time) -> np.ndarray:
        content = []
        for frame, timestamp in zip(frames, timestamps):
            image = Image.fromarray(frame).convert("RGB")
            image.thumbnail((FRAME_MAX_SIDE, FRAME_MAX_SIDE), Image.Resampling.LANCZOS)
            if self.local_model is not None:
                image_content = {"type": "image", "image": image}
            else:
                buffer = BytesIO()
                image.save(buffer, format="JPEG")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                image_content = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
            content.extend([
                {"type": "text", "text": f"Frame at {timestamp - start_time:.3f}s within this clip."},
                image_content,
            ])
        if subtitles:
            text = "\n".join(
                f"{max(0, item['start_time'] - start_time):.3f}s - "
                f"{item['end_time'] - start_time:.3f}s: {item['subtitle']}"
                for item in subtitles
            )
            content.append({"type": "text", "text": f"Subtitles overlapping this clip:\n{text}"})
        return self._embed(content)
