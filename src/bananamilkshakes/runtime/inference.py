"""Stateful, single-stream autoregressive execution."""

from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock

import torch
from torch import Tensor

from ..core.foundation import (
    ARCHITECTURE,
    TokenValidationError,
    attachment_sites,
)
from ..core.foundation_checkpoint import state_fingerprint
from .adapters import AdapterRegistry


@dataclass(frozen=True)
class ArchitectureMetadata:
    architecture: str
    config: object
    dtype: torch.dtype
    device: torch.device
    attachment_sites: tuple[str, ...]


class CacheState(StrEnum):
    EMPTY = "empty"
    READY = "ready"
    INVALIDATED = "invalidated"
    CLOSED = "closed"


@dataclass(frozen=True)
class SessionState:
    cache_state: CacheState
    cached_length: int
    active_adapter: str | None


@dataclass(frozen=True)
class _SessionBatchDescriptor:
    model: object
    model_signature: object
    cache_signature_valid: bool
    placement: tuple
    backend: tuple
    adapter_signature: object
    adapter_branches: object
    cache_layout: tuple
    cached_length: int


class InferenceSession:
    def __init__(self, model, *, tokenizer_path=None):
        self._model = model
        self._lock = Lock()
        self._adapters = AdapterRegistry(tokenizer_path)
        self._clear_cache(CacheState.EMPTY)

    def _require_open(self):
        if self._cache_state is CacheState.CLOSED:
            raise RuntimeError("Inference session is closed")

    @contextmanager
    def _change(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Inference session is busy")
        try:
            yield
        finally:
            self._lock.release()

    def load_adapter(self, name, path=None, *, expected_tokenizer_sha256=None):
        """Install a JSON manifest, or a named legacy Safetensors checkpoint."""
        if path is None:
            name, path = None, name
        with self._change():
            self._require_open()
            if getattr(self._model, "architecture", ARCHITECTURE) != ARCHITECTURE:
                raise ValueError(
                    "BNNMS adapters are incompatible with this architecture"
                )
            return self._adapters.load(
                name,
                path,
                self._model,
                expected_tokenizer_sha256=expected_tokenizer_sha256,
            )

    def list_adapters(self):
        with self._lock:
            return () if self._adapters is None else self._adapters.list()

    def attach_adapter(self, name):
        """Prepare all declared sites. The adapter starts inactive."""
        with self._change():
            self._require_open()
            if getattr(self._model, "architecture", ARCHITECTURE) != ARCHITECTURE:
                raise ValueError(
                    "BNNMS adapters are incompatible with this architecture"
                )
            self._adapters.attach(
                name,
                self._model.embedding.weight.device,
                self._model_signature(),
                self._fingerprint(),
            )

    def activate_adapter(self, name=None):
        with self._change():
            self._require_open()
            signature = self._model_signature()
            if name is not None:
                changed = self._adapters.switch(
                    name,
                    self._model.embedding.weight.device,
                    signature,
                    self._fingerprint,
                )
            else:
                changed = not self._adapters.active
                self._adapters.activate(signature)
            if changed:
                self._clear_cache(CacheState.INVALIDATED)

    def deactivate_adapter(self):
        with self._change():
            self._require_open()
            if self._adapters.active:
                self._adapters.deactivate()
                self._clear_cache(CacheState.INVALIDATED)

    def detach_adapter(self):
        """Remove the attachment. Leave the checkpoint installed for reuse."""
        with self._change():
            self._require_open()
            was_active = self._adapters.active
            self._adapters.detach()
            if was_active:
                self._clear_cache(CacheState.INVALIDATED)

    @property
    def metadata(self) -> ArchitectureMetadata:
        with self._lock:
            self._require_open()
            weight = self._model.embedding.weight
            config = self._model.config
            return ArchitectureMetadata(
                getattr(self._model, "architecture", ARCHITECTURE),
                config,
                weight.dtype,
                weight.device,
                attachment_sites(config)
                if getattr(self._model, "architecture", ARCHITECTURE) == ARCHITECTURE
                else (),
            )

    def reset(self):
        """Release cached tensors and return an open session to empty."""
        with self._change():
            self._require_open()
            self._clear_cache(CacheState.EMPTY)

    def close(self):
        """Release this session's resources. Closing twice has the same effect."""
        with self._change():
            self._clear_cache(CacheState.CLOSED)
            self._adapters = None
            self._model = None

    def _clear_cache(self, state: CacheState):
        self._cache = None
        self._signature = None
        self._cache_state = state

    def _fingerprint(self):
        return state_fingerprint(self._model.state_dict())

    def _model_signature(self):
        # Include parameter identity and mutation counters to catch load_state_dict and moves.
        tensors = (*self._model.parameters(), *self._model.buffers())
        weights = tuple(
            (id(t), t.device, t.dtype, None if torch.is_inference(t) else t._version)
            for t in tensors
        )
        return self._model.config, weights

    @property
    def state(self) -> SessionState:
        with self._lock:
            if self._cache_state is CacheState.READY:
                self._check_cache_signature(self._model_signature())
            length = 0 if self._cache is None else self._cache[0][0].size(2)
            active = None if self._adapters is None else self._adapters.active_name
            return SessionState(self._cache_state, length, active)

    @property
    def cached_length(self) -> int:
        return self.state.cached_length

    def _check_cache_signature(self, signature):
        if self._cache_state is CacheState.READY and self._signature != signature:
            self._clear_cache(CacheState.INVALIDATED)

    def _batch_descriptor_locked(self) -> _SessionBatchDescriptor:
        """Describe compatibility for internal batching with this lock held.

        The returned descriptor contains no KV tensor references. Cache data is
        copied only by ``_copy_cache_for_batch_locked`` after every participant
        has passed compatibility validation.
        """
        self._require_open()
        signature = self._model_signature()
        if self._cache_state is not CacheState.READY or self._cache is None:
            raise RuntimeError("Batched decode requires a ready session cache")
        if len(self._cache) != self._model.config.layers:
            raise RuntimeError("Session cache has an invalid layer count")

        layouts = []
        cache_length = None
        for pair in self._cache:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise RuntimeError("Session cache entries must be key/value pairs")
            key, value = pair
            if (
                not isinstance(key, Tensor)
                or not isinstance(value, Tensor)
                or key.ndim != 4
                or value.ndim != 4
                or key.size(0) != 1
                or value.size(0) != 1
                or key.size(2) != value.size(2)
            ):
                raise RuntimeError(
                    "Batched decode requires batch-one rank-four KV caches"
                )
            length = key.size(2)
            if cache_length is None:
                cache_length = length
            elif cache_length != length:
                raise RuntimeError("Session layers have inconsistent cached lengths")
            layouts.append(
                tuple(
                    (
                        tuple(tensor.shape[1:]),
                        tuple(tensor.stride()[1:]),
                        tensor.dtype,
                        tensor.device,
                        tensor.layout,
                    )
                    for tensor in (key, value)
                )
            )

        embedding = self._model.embedding
        backend = (
            getattr(self._model, "execution_backend_name", None),
            getattr(self._model, "native_worker_count", None),
        )
        if self._adapters.active:
            name = self._adapters._attached
            if name is None or name not in self._adapters._installed:
                raise RuntimeError("Active adapter attachment is inconsistent")
            info, branches = self._adapters._installed[name]
            adapter_signature = (name, info)
        else:
            adapter_signature, branches = None, None
        return _SessionBatchDescriptor(
            model=self._model,
            model_signature=signature,
            cache_signature_valid=self._signature == signature,
            placement=(embedding.weight.device, embedding.weight.dtype),
            backend=backend,
            adapter_signature=adapter_signature,
            adapter_branches=branches,
            cache_layout=tuple(layouts),
            cached_length=cache_length or 0,
        )

    def _copy_cache_for_batch_locked(self) -> tuple[tuple[Tensor, Tensor], ...]:
        """Return independently owned KV copies; caller holds this session lock."""
        if self._cache is None or self._cache_state is not CacheState.READY:
            raise RuntimeError("Session cache is unavailable for batched decode")
        return tuple(
            (key.detach().clone(), value.detach().clone()) for key, value in self._cache
        )

    def _commit_batched_decode_locked(self, signature, cache) -> None:
        """Publish staged KV results to this session only; caller holds its lock."""
        self._signature = signature
        self._cache = cache
        self._cache_state = CacheState.READY

    def _invalidate_batched_decode_locked(self) -> None:
        """Invalidate only this session after a shared model execution failure."""
        self._clear_cache(CacheState.INVALIDATED)

    @torch.inference_mode()
    def forward(self, tokens: Tensor) -> Tensor:
        """Score a full prefix without altering session state."""
        with self._lock:
            self._require_open()
            signature = self._model_signature() if self._adapters.active else None
            return self._score(tokens, None, signature)[0]

    def _score(self, tokens, previous, signature, *, last_logits_only=False):
        adapters = self._adapters.branches(signature) if self._adapters.active else None
        if last_logits_only and previous is None:
            last_score = getattr(self._model, "forward_with_kv_last", None)
            if last_score is not None:
                return last_score(tokens, adapters=adapters)
        result = self._model.forward_with_kv(tokens, previous, adapters=adapters)
        if last_logits_only and previous is None:
            return result[0][:, -1:, :], result[1]
        return result

    @contextmanager
    def _cache_execution(self, *, preserve_validation_errors=False):
        try:
            yield
        except BaseException as error:
            if not (
                preserve_validation_errors and isinstance(error, TokenValidationError)
            ):
                self._clear_cache(CacheState.INVALIDATED)
            raise

    def _update_cache(self, tokens, previous, signature, *, last_logits_only=False):
        # Validation errors leave an existing cache intact. Execution failures retire it.
        with self._cache_execution(preserve_validation_errors=True):
            logits, cache = self._score(
                tokens, previous, signature, last_logits_only=last_logits_only
            )
            self._signature = signature
            self._cache = cache
            self._cache_state = CacheState.READY
            return logits

    @torch.inference_mode()
    def prefill(self, tokens: Tensor) -> Tensor:
        """Replace the session state with a full prefix."""
        with self._lock:
            self._require_open()
            return self._update_cache(tokens, None, self._model_signature())

    @torch.inference_mode()
    def prefill_for_generation(self, tokens: Tensor) -> Tensor:
        """Prefill the complete cache and return only the final-position logits."""
        with self._lock:
            self._require_open()
            return self._prefill_generation(tokens)

    def _prefill_generation(self, tokens: Tensor) -> Tensor:
        return self._update_cache(
            tokens, None, self._model_signature(), last_logits_only=True
        )

    @torch.inference_mode()
    def decode(self, tokens: Tensor) -> Tensor:
        """Append one token per batch entry to a prefetched prefix."""
        with self._lock:
            self._require_open()
            if (
                not isinstance(tokens, Tensor)
                or tokens.ndim != 2
                or tokens.size(1) != 1
            ):
                raise TokenValidationError(
                    "Cached decode expects one token per batch entry"
                )
            return self._decode(tokens)

    def _decode(self, tokens):
        if self._cache_state is CacheState.READY:
            signature = self._model_signature()
            self._check_cache_signature(signature)
        if self._cache_state is not CacheState.READY:
            raise RuntimeError(
                f"Prefill the cache before decoding (cache is {self._cache_state})"
            )
        return self._update_cache(tokens, self._cache, signature)

    @torch.inference_mode()
    def generate(self, tokens: Tensor, max_new_tokens: int) -> Tensor:
        """Greedily append a fixed number of tokens, retaining the full result in the cache."""
        with self._lock:
            self._require_open()
            if type(max_new_tokens) is not int or max_new_tokens < 0:
                raise ValueError("max_new_tokens must be a nonnegative integer")
            if (
                not isinstance(tokens, Tensor)
                or tokens.ndim != 2
                or tokens.size(1) + max_new_tokens > self._model.config.max_seq_len
            ):
                raise ValueError("Prompt and generation must fit within max_seq_len")
            logits = self._prefill_generation(tokens)
            with self._cache_execution():
                sequence = [tokens]
                for _ in range(max_new_tokens):
                    token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    sequence.append(token)
                    logits = self._decode(token)
                return torch.cat(sequence, dim=1)

    @torch.inference_mode()
    def generate_stream(self, tokens: Tensor, max_new_tokens: int):
        """Yield greedy tokens as they are selected, including the prompt first."""
        with self._lock:
            self._require_open()
            if type(max_new_tokens) is not int or max_new_tokens < 0:
                raise ValueError("max_new_tokens must be a nonnegative integer")
            if (
                not isinstance(tokens, Tensor)
                or tokens.ndim != 2
                or tokens.size(1) + max_new_tokens > self._model.config.max_seq_len
            ):
                raise ValueError("Prompt and generation must fit within max_seq_len")
            logits = self._prefill_generation(tokens)
            with self._cache_execution():
                for _ in range(max_new_tokens):
                    token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    yield token
                    logits = self._decode(token)
