"""Deterministic single-session modular inference for a frozen Qwen3 model."""

from __future__ import annotations

import copy
import math
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, RLock

import torch
from torch import Tensor, nn

from ..core.qwen3 import load_qwen3_foundation, load_qwen3_tokenizer
from ..modules.qwen3_format4 import active_composition_identity
from ..modules.qwen3_residual import validate_module_id
from .qwen3_residency import ModuleStatus, Qwen3ModelResidency


@dataclass(frozen=True)
class GenerationStep:
    token_id: int | None
    done: bool
    finish_reason: str | None = None


class Qwen3InferenceSession:
    """One serialized inference stream with exact token history and modular KV state."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer=None,
        *,
        residency: Qwen3ModelResidency | None = None,
        context_size: int | None = None,
    ):
        if residency is None:
            residency = Qwen3ModelResidency(
                model,
                tokenizer,
                close_when_idle=True,
                context_size=context_size,
            )
        elif residency.model is not model:
            raise ValueError("Session model must belong to its Qwen3 residency")
        elif context_size is not None and context_size != residency.context_limit:
            raise ValueError("A shared residency owns the session context limit")
        self._residency = residency
        self._model = residency.model
        self._tokenizer = residency.tokenizer
        self._device = residency.device
        self._foundation_identity = residency.foundation_identity
        self._foundation_fingerprint = residency.foundation_fingerprint
        self._foundation_parameters = residency._foundation_parameters
        self._owner = residency.execution_owner
        self._loaded = residency.loaded
        self._active: frozenset[str] = frozenset()
        self._active_components: dict[tuple[str, str], str] = {}
        self._revision = 0
        self._lock = RLock()
        self._closed = False
        self._history: list[int] = []
        self._cache = None
        self._cache_tokens: tuple[int, ...] = ()
        self._cache_revision: int | None = None
        self._next_logits: Tensor | None = None
        self._cache_argument = residency.cache_argument
        self._generation = None
        self._sampling_generator = torch.Generator(device=self._device)
        self._sampling_generator.manual_seed(secrets.randbits(63))
        residency._register_session(self)

    @classmethod
    def from_pretrained(
        cls,
        path,
        *,
        device: str | torch.device = "cpu",
        tokenizer: bool = True,
        context_size: int | None = None,
    ) -> Qwen3InferenceSession:
        model = load_qwen3_foundation(path, device=device)
        tok = load_qwen3_tokenizer(path) if tokenizer else None
        try:
            return cls(model, tok, context_size=context_size)
        except Exception:
            del model
            raise

    @contextmanager
    def _operation(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Qwen3 inference session is busy")
        try:
            self._require_open()
            yield
        finally:
            self._lock.release()

    def _require_open(self):
        if self._closed:
            raise RuntimeError("Qwen3 inference session is closed")

    def _require_model(self):
        if self._model is None:
            raise RuntimeError("Qwen3 inference session is closed")
        return self._model

    def _verify_foundation(self):
        self._residency.verify_foundation()

    @property
    def device(self) -> torch.device:
        with self._operation():
            return self._device

    @property
    def foundation_identity(self) -> dict:
        with self._operation():
            return copy.deepcopy(self._foundation_identity)

    @property
    def foundation_fingerprint(self) -> str:
        with self._operation():
            return self._foundation_fingerprint

    @property
    def composition_revision(self) -> int:
        with self._operation():
            return self._revision

    @property
    def conversation_tokens(self) -> tuple[int, ...]:
        with self._operation():
            return tuple(self._history)

    @property
    def active_modules(self) -> tuple[str, ...]:
        with self._operation():
            return tuple(sorted(self._active))

    @property
    def active_components(self) -> tuple[tuple[str, str, str], ...]:
        with self._operation():
            return tuple(
                sorted(
                    (a, b, identity)
                    for (a, b), identity in self._active_components.items()
                )
            )

    @property
    def active_component_fingerprint(self) -> str:
        with self._operation():
            foundation = self._residency.portable_foundation_identity_fingerprint
            if foundation is None:
                raise RuntimeError("Portable foundation identity is unavailable")
            rows = []
            for pair, identity in self._active_components.items():
                loaded = self._residency.loaded_format4[(*pair, identity)]
                rows.append(
                    {
                        "logical_module_id": pair[0],
                        "component_id": pair[1],
                        "component_identity_sha256": identity,
                        "dependencies": loaded.component["dependencies"],
                    }
                )
            return active_composition_identity(rows, foundation)

    def list_loaded_modules(self) -> tuple[ModuleStatus, ...]:
        with self._operation():
            return self._residency.list_loaded_modules(session=self)

    @property
    def loaded_parameter_bytes(self) -> int:
        with self._operation():
            return sum(module.tensor_payload_bytes for module in self._loaded.values())

    @property
    def active_parameter_bytes(self) -> int:
        with self._operation():
            return sum(
                self._loaded[module_id].tensor_payload_bytes
                for module_id in self._active
            )

    @property
    def cache_is_valid(self) -> bool:
        with self._operation():
            return (
                self._cache is not None
                and self._cache_revision == self._revision
                and self._cache_tokens
                == tuple(self._history[: len(self._cache_tokens)])
            )

    def load_module(
        self,
        path,
        *,
        module_id: str | None = None,
        expected_fingerprint: str | None = None,
    ) -> ModuleStatus:
        with self._operation():
            loaded = self._residency.load_module(
                path,
                module_id=module_id,
                expected_fingerprint=expected_fingerprint,
            )
            return next(
                status
                for status in self.list_loaded_modules()
                if status.module_id == loaded.module_id
            )

    def _validate_composition(self, module_ids) -> frozenset[str]:
        return self._residency.validate_composition(module_ids)

    def replace_active_modules(self, module_ids) -> bool:
        with self._operation():
            return self.replace_active_composition(module_ids, self._active_components)

    def replace_active_composition(self, module_ids, components) -> bool:
        with self._operation():
            requested_modules = self._validate_composition(module_ids)
            requested_components = self._residency.validate_format4_composition(
                components
            )
            if requested_modules.intersection(pair[0] for pair in requested_components):
                raise ValueError(
                    "A logical module cannot have both legacy and format-4 providers active"
                )
            changed = (requested_modules != self._active) or (
                requested_components != self._active_components
            )
            self._ensure_composition_change_allowed(requested_modules)
            self._ensure_component_change_allowed(requested_components)
            if not changed:
                return False
            with self._residency._registry_lock:
                self._residency.set_session_composition(self, requested_modules)
                self._active_components = requested_components
            self._revision += 1
            self._invalidate_cache()
            return True

    def replace_active_components(self, components) -> bool:
        with self._operation():
            return self.replace_active_composition(self._active, components)

    def activate_format4_component(self, key) -> bool:
        with self._operation():
            candidate = tuple(key)
            requested = dict(self._active_components)
            requested[(candidate[0], candidate[1])] = candidate[2]
            return self.replace_active_components(requested.items())

    def deactivate_format4_component(
        self, logical_module_id: str, component_id: str
    ) -> bool:
        with self._operation():
            requested = dict(self._active_components)
            pair = (logical_module_id, component_id)
            if pair not in requested:
                return False
            del requested[pair]
            return self.replace_active_components(requested.items())

    def replace_format4_eos(self, key) -> bool:
        with self._operation():
            loaded = self._residency.loaded_format4.get(tuple(key))
            if (
                loaded is None
                or loaded.component["component_type"].endswith("eos_logit_residual")
                is False
            ):
                raise ValueError("Expected a loaded EOS component")
            requested = {
                pair: identity
                for pair, identity in self._active_components.items()
                if self._residency.loaded_format4[
                    (pair[0], pair[1], identity)
                ].component["component_type"]
                != "qwen3.eos_logit_residual"
            }
            requested[loaded.pair] = loaded.component["component_identity_sha256"]
            return self.replace_active_components(requested.items())

    def _ensure_component_change_allowed(self, requested):
        state = self._generation
        if (
            requested != self._active_components
            and state is not None
            and state["done_reason"] is None
        ):
            raise RuntimeError("Composition cannot change during active generation")

    def activate_module(self, module_id: str) -> bool:
        with self._operation():
            validate_module_id(module_id)
            if module_id in self._active:
                return False
            requested = self._validate_composition((*self._active, module_id))
            self._ensure_composition_change_allowed(requested)
            changed = self._residency.set_session_composition(self, requested)
            if not changed:
                return False
            self._revision += 1
            self._invalidate_cache()
            return True

    def deactivate_module(self, module_id: str) -> bool:
        with self._operation():
            validate_module_id(module_id)
            if module_id not in self._active:
                return False
            requested = self._validate_composition(self._active - {module_id})
            self._ensure_composition_change_allowed(requested)
            changed = self._residency.set_session_composition(self, requested)
            if not changed:
                return False
            self._revision += 1
            self._invalidate_cache()
            return True

    def unload_module(self, module_id: str) -> None:
        with self._operation():
            self._residency.unload_module(module_id)

    def _invalidate_cache(self):
        self._cache = None
        self._cache_tokens = ()
        self._cache_revision = None
        self._next_logits = None

    def _ensure_composition_change_allowed(self, requested):
        state = self._generation
        if (
            requested != self._active
            and state is not None
            and state["done_reason"] is None
        ):
            raise RuntimeError("Composition cannot change during active generation")

    def _tokens(self, input_ids: Tensor) -> Tensor:
        if not isinstance(input_ids, Tensor) or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be an int64 tensor")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have shape [1, nonempty sequence]")
        return input_ids.to(self._device)

    def _context_limit(self) -> int:
        return self._residency.context_limit

    @property
    def context_limit(self) -> int:
        with self._operation():
            return self._context_limit()

    def _check_context_length(self, length: int) -> None:
        if length > self._context_limit():
            raise ValueError(
                f"Conversation would exceed the model context limit "
                f"({length} > {self._context_limit()} tokens)"
            )

    def _model_call(
        self, input_ids: Tensor, *, cache=None, use_cache: bool, logits_to_keep=0
    ):
        self._require_model()
        return self._residency.forward(
            self,
            input_ids,
            cache=cache,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
        )

    def forward(self, input_ids: Tensor) -> Tensor:
        with self._operation():
            tokens = self._tokens(input_ids)
            logits, _ = self._model_call(tokens, use_cache=False)
            return logits

    def _record_cache(self, cache, tokens: tuple[int, ...], logits: Tensor):
        self._cache = cache
        self._cache_tokens = tokens
        self._cache_revision = self._revision
        self._next_logits = logits[:, -1:, :]

    def _replay(self) -> Tensor:
        if not self._history:
            raise RuntimeError("There is no conversation history to replay")
        self._invalidate_cache()
        try:
            ids = torch.tensor([self._history], dtype=torch.long, device=self._device)
            logits, cache = self._model_call(ids, use_cache=True)
            self._record_cache(cache, tuple(self._history), logits)
            return logits[:, -1:, :]
        except Exception:
            self._invalidate_cache()
            raise

    def replay_history(self) -> Tensor:
        with self._operation():
            return self._replay()

    def _ensure_cache(self) -> Tensor:
        if not self._history:
            raise RuntimeError("Prefill a conversation before cached decoding")
        if self._cache is None or self._cache_revision != self._revision:
            return self._replay()
        if self._cache_tokens != tuple(self._history[: len(self._cache_tokens)]):
            return self._replay()
        if len(self._cache_tokens) < len(self._history):
            suffix = self._history[len(self._cache_tokens) :]
            ids = torch.tensor([suffix], dtype=torch.long, device=self._device)
            try:
                logits, cache = self._model_call(ids, cache=self._cache, use_cache=True)
                self._record_cache(cache, tuple(self._history), logits)
            except Exception:
                self._invalidate_cache()
                raise
        if self._next_logits is None:
            return self._replay()
        return self._next_logits

    def _append_tokens(self, tokens: Tensor) -> Tensor:
        ids = [int(value) for value in tokens[0].tolist()]
        self._check_context_length(len(self._history) + len(ids))
        if not self._history:
            self._history = ids
            return self._replay()
        self._ensure_cache()
        self._history.extend(ids)
        try:
            output, cache = self._model_call(tokens, cache=self._cache, use_cache=True)
            self._record_cache(cache, tuple(self._history), output)
            return output[:, -1:, :]
        except Exception:
            self._invalidate_cache()
            raise

    def prefill(self, input_ids: Tensor) -> Tensor:
        with self._operation():
            if self._history:
                raise RuntimeError(
                    "Reset the session before starting a new conversation"
                )
            return self._append_tokens(self._tokens(input_ids))

    def continue_with(self, input_ids: Tensor) -> Tensor:
        with self._operation():
            return self._append_tokens(self._tokens(input_ids))

    def decode(self, input_ids: Tensor) -> Tensor:
        """Append tokens only when the current KV cache matches this composition."""
        with self._operation():
            if not self.cache_is_valid:
                raise RuntimeError(
                    "KV cache is stale; replay the conversation before decoding"
                )
            if not self._history:
                raise RuntimeError("Prefill before decoding")
            return self._append_tokens(self._tokens(input_ids))

    def _add_prompt(self, input_ids: Tensor | None) -> Tensor:
        if input_ids is None:
            return self._ensure_cache()
        tokens = self._tokens(input_ids)
        ids = [int(value) for value in tokens[0].tolist()]
        if not self._history:
            return self._append_tokens(tokens)
        if len(ids) < len(self._history):
            raise ValueError(
                "A full prompt cannot be shorter than committed conversation history; "
                "use reset before replacing it"
            )
        if ids[: len(self._history)] != self._history:
            self._check_context_length(len(ids))
            self._history = ids
            self._invalidate_cache()
            return self._replay()
        suffix = ids[len(self._history) :]
        logits = self._ensure_cache()
        if suffix:
            self._check_context_length(len(self._history) + len(suffix))
            self._history.extend(suffix)
            try:
                appended = torch.tensor([suffix], dtype=torch.long, device=self._device)
                output, cache = self._model_call(
                    appended, cache=self._cache, use_cache=True
                )
                self._record_cache(cache, tuple(self._history), output)
                logits = output[:, -1:, :]
            except Exception:
                self._invalidate_cache()
                raise
        return logits

    def _uncached_prompt(self, input_ids: Tensor | None) -> Tensor:
        if input_ids is not None:
            tokens = self._tokens(input_ids)
            ids = [int(value) for value in tokens[0].tolist()]
            if not self._history:
                self._check_context_length(len(ids))
                self._history = ids
            elif len(ids) < len(self._history):
                raise ValueError(
                    "A full prompt cannot be shorter than committed conversation history; "
                    "use reset before replacing it"
                )
            elif ids[: len(self._history)] != self._history:
                self._check_context_length(len(ids))
                self._history = ids
                self._invalidate_cache()
            elif len(ids) > len(self._history):
                self._check_context_length(len(ids))
                self._history.extend(ids[len(self._history) :])
        if not self._history:
            raise RuntimeError("Provide a prompt or prefill the conversation first")
        self._check_context_length(len(self._history))
        self._invalidate_cache()
        ids = torch.tensor([self._history], dtype=torch.long, device=self._device)
        logits, _ = self._model_call(ids, use_cache=False, logits_to_keep=1)
        return logits[:, -1:, :]

    @staticmethod
    def _validate_generation_options(
        max_new_tokens, use_cache, temperature, top_p, on_token, cancel_event
    ):
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if type(use_cache) is not bool:
            raise ValueError("use_cache must be a boolean")
        if (
            not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature must be a finite nonnegative number")
        if (
            not isinstance(top_p, (int, float))
            or not math.isfinite(top_p)
            or not 0 < top_p <= 1
        ):
            raise ValueError("top_p must be in (0, 1]")
        if on_token is not None and not callable(on_token):
            raise ValueError("on_token must be callable")
        if cancel_event is not None and not callable(
            getattr(cancel_event, "is_set", None)
        ):
            raise ValueError("cancel_event must provide is_set()")

    def _begin_generation(
        self,
        input_ids,
        *,
        max_new_tokens,
        use_cache,
        temperature,
        top_p,
        on_token,
        cancel_event,
        generator,
    ):
        logits = (
            self._add_prompt(input_ids)
            if use_cache
            else self._uncached_prompt(input_ids)
        )
        self._generation = self._new_generation_state(
            logits,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            temperature=temperature,
            top_p=top_p,
            on_token=on_token,
            cancel_event=cancel_event,
            generator=generator,
        )

    def _new_generation_state(
        self,
        logits,
        *,
        max_new_tokens,
        use_cache,
        temperature,
        top_p,
        on_token,
        cancel_event,
        generator,
    ):
        stop_ids = set()
        eos = self._model.config.eos_token_id
        stop_ids.update(eos if isinstance(eos, list) else [eos])
        if self._tokenizer is not None:
            im_end = self._tokenizer.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0:
                stop_ids.add(im_end)
        return {
            "logits": logits,
            "composition_revision": self._revision,
            "composition_ids": tuple(sorted(self._active)),
            "composition_components": tuple(
                sorted(
                    (a, b, identity)
                    for (a, b), identity in self._active_components.items()
                )
            ),
            "max_new_tokens": max_new_tokens,
            "use_cache": use_cache,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "on_token": on_token,
            "cancel_event": cancel_event,
            "generator": generator,
            "stop_ids": stop_ids,
            "generated": [],
            "done_reason": "length" if max_new_tokens == 0 else None,
        }

    def stage_generation(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        use_cache: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        on_token=None,
        cancel_event: Event | None = None,
        _generator: torch.Generator | None = None,
    ) -> None:
        """Prepare a prompt for an explicit equal-length batch prefill."""
        self._validate_generation_options(
            max_new_tokens, use_cache, temperature, top_p, on_token, cancel_event
        )
        with self._operation():
            if self._history or self._generation is not None:
                raise RuntimeError("Batched generation requires a fresh session")
            tokens = self._tokens(input_ids)
            self._check_context_length(tokens.size(1))
            self._generation = self._new_generation_state(
                None,
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                temperature=temperature,
                top_p=top_p,
                on_token=on_token,
                cancel_event=cancel_event,
                generator=(
                    _generator if _generator is not None else self._sampling_generator
                ),
            )
            self._generation["pending_prompt"] = tokens.detach().clone()

    def _sample_next_token(self, state) -> int:
        logits = state["logits"]
        temperature = state["temperature"]
        if temperature == 0:
            return int(logits[:, -1, :].argmax(dim=-1).item())
        scores = logits[:, -1, :].float() / temperature
        probabilities = torch.softmax(scores, dim=-1)
        if state["top_p"] < 1:
            sorted_probabilities, sorted_indices = probabilities.sort(
                descending=True, dim=-1
            )
            remove = (
                sorted_probabilities.cumsum(dim=-1) - sorted_probabilities
                >= state["top_p"]
            )
            sorted_probabilities[remove] = 0
            probabilities = torch.zeros_like(probabilities).scatter(
                -1, sorted_indices, sorted_probabilities
            )
        return int(
            torch.multinomial(probabilities, 1, generator=state["generator"]).item()
        )

    def start_generation(
        self,
        input_ids: Tensor | None = None,
        *,
        max_new_tokens: int = 32,
        use_cache: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        on_token=None,
        cancel_event: Event | None = None,
        _generator: torch.Generator | None = None,
    ) -> None:
        """Prepare one session's prompt and logits before bounded token steps."""
        self._validate_generation_options(
            max_new_tokens, use_cache, temperature, top_p, on_token, cancel_event
        )
        with self._operation():
            self._begin_generation(
                input_ids,
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                temperature=temperature,
                top_p=top_p,
                on_token=on_token,
                cancel_event=cancel_event,
                generator=(
                    _generator if _generator is not None else self._sampling_generator
                ),
            )

    def advance_generation(self) -> GenerationStep:
        """Commit at most one token and perform at most one next-logit forward."""
        with self._operation():
            state = self._generation
            if state is None:
                raise RuntimeError("Call start_generation before advancing")
            if (
                state["composition_revision"] != self._revision
                or state["composition_ids"] != tuple(sorted(self._active))
                or state.get("composition_components", ())
                != tuple(
                    sorted(
                        (a, b, identity)
                        for (a, b), identity in self._active_components.items()
                    )
                )
            ):
                raise RuntimeError("Composition cannot change during active generation")
            if "pending_prompt" in state:
                raise RuntimeError("Complete staged batch prefill before advancing")
            if state["done_reason"] is not None:
                return GenerationStep(None, True, state["done_reason"])
            cancel_event = state["cancel_event"]
            if cancel_event is not None and cancel_event.is_set():
                state["done_reason"] = "cancelled"
                return GenerationStep(None, True, "cancelled")
            self._check_context_length(len(self._history) + 1)
            next_id = self._sample_next_token(state)
            state["generated"].append(next_id)
            self._history.append(next_id)
            callback = state["on_token"]
            if callback is not None:
                try:
                    callback(next_id)
                except BaseException:
                    self._invalidate_cache()
                    self._generation = None
                    raise
            if cancel_event is not None and cancel_event.is_set():
                state["done_reason"] = "cancelled"
            elif next_id in state["stop_ids"]:
                state["done_reason"] = "stop"
            elif (
                len(state["generated"]) >= state["max_new_tokens"]
                or len(self._history) == self._context_limit()
            ):
                state["done_reason"] = "length"
            if state["done_reason"] is not None:
                return GenerationStep(next_id, True, state["done_reason"])
            token = torch.tensor([[next_id]], dtype=torch.long, device=self._device)
            try:
                if state["use_cache"]:
                    state["logits"], cache = self._model_call(
                        token, cache=self._cache, use_cache=True
                    )
                    self._record_cache(cache, tuple(self._history), state["logits"])
                else:
                    ids = torch.tensor(
                        [self._history], dtype=torch.long, device=self._device
                    )
                    state["logits"], _ = self._model_call(
                        ids, use_cache=False, logits_to_keep=1
                    )
                    state["logits"] = state["logits"][:, -1:, :]
            except BaseException:
                self._invalidate_cache()
                self._generation = None
                raise
            return GenerationStep(next_id, False)

    def generate(
        self,
        input_ids: Tensor | None = None,
        *,
        max_new_tokens: int = 32,
        use_cache: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        on_token=None,
        cancel_event: Event | None = None,
    ) -> Tensor:
        self._validate_generation_options(
            max_new_tokens, use_cache, temperature, top_p, on_token, cancel_event
        )
        with self._operation():
            self._begin_generation(
                input_ids,
                max_new_tokens=max_new_tokens,
                use_cache=use_cache,
                temperature=temperature,
                top_p=top_p,
                on_token=on_token,
                cancel_event=cancel_event,
                generator=self._sampling_generator,
            )
            generated = []
            while True:
                step = self.advance_generation()
                if step.token_id is not None:
                    generated.append(step.token_id)
                if step.done:
                    return torch.tensor(
                        [generated], dtype=torch.long, device=self._device
                    )

    def _render_chat_prompt(
        self, messages, *, enable_thinking: bool | None = None
    ) -> Tensor:
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean or None")
        kwargs = {}
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        encoded = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            **kwargs,
        )
        if not isinstance(encoded, Tensor):
            encoded = encoded["input_ids"]
        return encoded

    def generate_chat(
        self,
        messages,
        *,
        max_new_tokens: int = 32,
        enable_thinking: bool | None = None,
        **generation_options,
    ) -> Tensor:
        with self._operation():
            if self._tokenizer is None:
                raise RuntimeError("This session has no local Qwen tokenizer")
            if self._history:
                raise RuntimeError(
                    "Use continue_chat or continue_with for an existing conversation"
                )
            encoded = self._render_chat_prompt(
                messages, enable_thinking=enable_thinking
            )
            return self.generate(
                encoded, max_new_tokens=max_new_tokens, **generation_options
            )

    def decode_output(
        self, token_ids: Tensor, *, skip_special_tokens: bool = True
    ) -> str:
        with self._operation():
            if self._tokenizer is None:
                raise RuntimeError("This session has no local Qwen tokenizer")
            if (
                not isinstance(token_ids, Tensor)
                or token_ids.dtype != torch.long
                or token_ids.ndim != 2
                or token_ids.shape[0] != 1
            ):
                raise ValueError(
                    "token_ids must be an int64 tensor with shape [1, sequence]"
                )
            return self._tokenizer.decode(
                token_ids[0].tolist(), skip_special_tokens=skip_special_tokens
            )

    def continue_chat(
        self,
        message: dict[str, str],
        *,
        max_new_tokens: int = 32,
        enable_thinking: bool | None = None,
        **generation_options,
    ) -> Tensor:
        with self._operation():
            if type(max_new_tokens) is not int or max_new_tokens < 0:
                raise ValueError("max_new_tokens must be a nonnegative integer")
            if self._tokenizer is None:
                raise RuntimeError("This session has no local Qwen tokenizer")
            if (
                not isinstance(message, dict)
                or message.get("role") != "user"
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError("continue_chat expects one user message")
            encoded = self._render_chat_prompt(
                [message], enable_thinking=enable_thinking
            )
            use_cache = generation_options.get("use_cache", False)
            temperature = generation_options.get("temperature", 0.0)
            top_p = generation_options.get("top_p", 1.0)
            if type(use_cache) is not bool:
                raise ValueError("use_cache must be a boolean")
            if (
                not isinstance(temperature, (int, float))
                or not math.isfinite(temperature)
                or temperature < 0
            ):
                raise ValueError("temperature must be a finite nonnegative number")
            if (
                not isinstance(top_p, (int, float))
                or not math.isfinite(top_p)
                or not 0 < top_p <= 1
            ):
                raise ValueError("top_p must be in (0, 1]")
            suffixes = []
            end_id = self._tokenizer.convert_tokens_to_ids("<|im_end|>")
            if (
                self._history
                and isinstance(end_id, int)
                and self._history[-1] != end_id
            ):
                suffixes.append(end_id)
            suffixes.extend(int(value) for value in self._tokens(encoded)[0].tolist())
            self._check_context_length(len(self._history) + len(suffixes))
            if use_cache:
                self._append_tokens(
                    torch.tensor([suffixes], dtype=torch.long, device=self._device)
                )
            else:
                self._history.extend(suffixes)
                self._invalidate_cache()
            return self.generate(max_new_tokens=max_new_tokens, **generation_options)

    def reset(self) -> None:
        with self._operation():
            self._history.clear()
            self._invalidate_cache()

    def close(self) -> None:
        close_residency = False
        with self._operation():
            self._active = frozenset()
            self._active_components.clear()
            self._history.clear()
            self._invalidate_cache()
            self._generation = None
            close_residency = self._residency._unregister_session(self)
            self._model = None
            self._tokenizer = None
            self._closed = True
        if close_residency:
            self._residency.close()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
