# Dependency and attribution inventory

This version-specific snapshot describes the environment used for REL-004 validation on 2026-12-04. `dependency-sbom.spdx.json` is SPDX 2.3 and records the 174 Python distributions visible to `.venv` (Python 3.14.8 with system site packages enabled), their exact versions, dependency relationships, and available license metadata. Metadata license fields are annotations, not an independent legal determination. `NOASSERTION` means a reliable SPDX expression was not available. This is not a lockfile.

## Project dependency groups

| Group | Requirement | Installed version in validation environment | Distribution relationship |
|---|---|---:|---|
| Runtime | `torch>=2.6` | `2.14.1` | Separately installed; platform wheel includes its own third-party components and notices. |
| Runtime | `safetensors>=0.4` | `0.8.0` | Separately installed. |
| Optional Qwen | `transformers>=4.51.0,<6.0` | `5.25.0.dev0` | Separately installed; this is a development build. |
| Optional serving | `starlette>=0.40,<2` | `1.10.0` | Separately installed. |
| Optional serving | `uvicorn>=0.30,<1` | `0.54.0` | Separately installed. |
| Optional BitNet | Transformers Git revision `d21298b52471723a64d23b607bcf586783b73c6f` | Not installed as this optional extra | Separately installed; source is not vendored. The environment's Transformers build is not evidence that the pinned fork was validated here. |
| Development | pytest | `9.1.1` | Not a runtime dependency. |
| Development | Ruff | `0.17.3` | Not a runtime dependency. |
| Development | `httpx>=0.27,<1` | `0.29.0` | Test/client extra only. |
| Build | `setuptools>=77` | `84.2.1` | Build backend; not a runtime dependency. |
| Build tool | pip | `26.2.2` | Environment installer, not part of project distributions. |

The SBOM contains all distributions visible to this validation environment, including transitive and unrelated tools. The IE wheel bundles project source and metadata, not PyTorch, Safetensors, Transformers, Starlette, Uvicorn, pytest, Ruff, HTTPX, setuptools, or pip. The sdist additionally includes synthetic test fixtures and approved documentation.

## Notices and source attribution

- The official Apache License 2.0 is included as `LICENSE`; package metadata declares `Apache-2.0`.
- `NOTICE` attributes the included format-4 normative copy to the training-side source by its verified SHA-256. The sanitized fixture digest is retained in its sidecar. The public upstream URL is not yet available and should be added when it is.
- No third-party Python implementation code is intentionally vendored in the wheel. The optional BitNet Transformers dependency is separate and fetched only when explicitly installed.
- Synthetic M59-shaped fixture tensors are generated locally from a fixed seed; the independent oracle uses PyTorch operations. They are not copied from upstream weights or source.
- PyTorch distributions include additional third-party components. Their exact notices vary by platform/build; retain and review the notices supplied with the specific PyTorch wheel used for deployment.
- The `native/*.cpp` and `native/*.hpp` files contain no copyright or third-party attribution headers. This checkout has no Git history, so authorship/provenance cannot be independently established from repository history here. BNNMS approved Apache-2.0 for BNNMS-owned IE source; before publication, the maintainer should confirm the native files are included in that ownership approval and that no external code was incorporated.

The project copyright holder's precise legal name was not provided, so this release preparation does not invent a copyright notice. BNNMS should provide the approved attribution string if one is required for public-facing notices. This inventory is not legal advice.
