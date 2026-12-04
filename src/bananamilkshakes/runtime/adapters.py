"""Session-local adapter lifecycle. The owning session serializes operations."""

from dataclasses import dataclass
from pathlib import Path

from ..modules.adapter_checkpoint import (
    AdapterInfo,
    artifact_sha256,
    load_adapter_checkpoint,
)


@dataclass(frozen=True)
class AdapterStatus:
    info: AdapterInfo
    attached: bool
    active: bool


class AdapterRegistry:
    def __init__(self, tokenizer_path):
        self._tokenizer_sha256 = (
            None if tokenizer_path is None else artifact_sha256(tokenizer_path)
        )
        self._installed = {}
        self._attached = None
        self._branches = None
        self._signature = None
        self.active = False

    def load(self, name, path, model, *, expected_tokenizer_sha256):
        if name is not None and (
            not isinstance(name, str) or not name.strip() or name in self._installed
        ):
            raise ValueError("Adapter name must be nonempty and unique")
        manifest = Path(path).suffix == ".json"
        if name is None and not manifest:
            raise ValueError("Legacy checkpoints require a runtime adapter name")
        info, branches = load_adapter_checkpoint(
            name,
            path,
            model,
            tokenizer_sha256=self._tokenizer_sha256,
            expected_tokenizer_sha256=expected_tokenizer_sha256,
            manifest=manifest,
        )
        if info.name in self._installed:
            raise ValueError("Adapter name must be unique")
        self._installed[info.name] = info, branches
        return info

    @property
    def active_name(self):
        return self._attached if self.active else None

    def list(self):
        return tuple(
            AdapterStatus(
                info, name == self._attached, self.active and name == self._attached
            )
            for name, (info, _) in self._installed.items()
        )

    def attach(self, name, device, signature, base_sha256):
        if self._attached is not None:
            raise RuntimeError("Detach the current adapter before attaching another")
        self._prepare_attachment(name, device, signature, base_sha256)

    def _prepare_attachment(self, name, device, signature, base_sha256):
        info, branches = self._installed[name]
        if info.base_sha256 != base_sha256:
            raise ValueError("Adapter base fingerprint mismatch")
        prepared = {site: branch.to(device) for site, branch in branches.items()}
        self._attached, self._branches, self._signature = name, prepared, signature

    def activate(self, signature):
        if self._attached is None:
            raise RuntimeError("Attach an adapter before activation")
        self._check_signature(signature)
        self.active = True

    def switch(self, name, device, signature, fingerprint):
        if self.active and self._attached == name:
            self._check_signature(signature)
            return False
        self._prepare_attachment(name, device, signature, fingerprint())
        self.active = True
        return True

    def deactivate(self):
        self.active = False

    def detach(self):
        self.deactivate()
        self._attached = self._branches = self._signature = None

    def branches(self, signature):
        if self.active:
            self._check_signature(signature)
            return self._branches
        return None

    def _check_signature(self, signature):
        if signature != self._signature:
            raise RuntimeError(
                "Foundation changed after attachment. Detach and validate the adapter again."
            )
