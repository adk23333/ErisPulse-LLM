# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-28

### Added

- Pass-through of reasoning controls on all inference methods and `model()`:
  `reasoning_effort` maps to SlimX `completion_options`, while `extra_body`
  fields (e.g. `{"enable_thinking": False}`) are merged into the outgoing
  request body for provider-specific switches. `completion_options` from
  `default_args`, aliases or call kwargs is now applied consistently and is
  part of the model cache key.

### Fixed

- `generate` / `stream` / `json` / `inspect` / `parallel` previously dropped
  `reasoning_effort`, `extra_body` and `completion_options` passed via kwargs,
  aliases or `default_args`; they are now forwarded to SlimX requests so
  thinking / reasoning mode can be disabled after migrating to this module.

## [0.1.0] - 2026-12-28

### Added

- ErisPulse module entry point: `erispulse.module` → `LLM = "ErisPulse_LLM:Main"`,
  exposed as `sdk.LLM`.
- Declarative configuration (`LLMConfig(BaseConfig)`) under the `[LLM]` section of
  `config/config.toml`: `default_model`, `timeout`, `retries`, `log_trace`,
  `default_args`, `providers` and `aliases`.
- Model resolution across aliases, `provider:model` strings and `default_model`,
  with credential fallback from alias overrides to provider config to SlimX
  environment variables, and inference-parameter merging from per-call kwargs to
  alias presets to `default_args`.
- Unified async API on `sdk.LLM`:
  - `generate()` — single-shot inference returning a full SlimX `Result`.
  - `stream()` / `stream_text()` — `StreamEvent` streaming and text-delta streaming.
  - `json()` — structured output parsed and repaired into a dataclass schema
    (`Result.data`).
  - `parallel()` — multi-model orchestration in `all`, `race`, `compare` and
    `judge` modes.
  - `inspect()` — dry-run inspection of the outgoing HTTP request without network I/O.
  - `model()` — factory for SlimX `Model` / `AsyncModel` instances with injected
    credentials, timeout, retries and log hooks.
  - `list_models()` / `describe_provider()` — model discovery and provider
    capability queries.
- Automatic async bridging for providers without native async: worker threads for
  non-streaming calls and a queue-based bridge for streaming.
- Request cancellation through `cancel_event`, cancellation on early stream exit,
  and teardown of all active requests during module unload / hot reload.
- Multimodal input passthrough (`images`, `documents`, `audio`) and SlimX `@tool` /
  `tool_runtime` support.
- Structured per-call trace logging with `log_trace = true` (provider, model,
  elapsed time, retries, usage; credentials stay redacted).
- Explicit exceptions: `LLMNotReadyError` when the module is not ready and
  `LLMConfigError` for unknown aliases or missing credentials; SlimX provider
  errors propagate unchanged.
- Strict-mode compatible module lifecycle (`BaseModule`, `BaseConfig`,
  `ModuleLoadStrategy`); the module is lazy-loaded (`lazy_load=True`) and
  initializes on first `sdk.LLM` access (or on an explicit `load_module` call).
- Configuration hot reload (`on_config_update`): applying a new configuration
  replaces the resolver and hooks and clears cached models for subsequent
  calls without cancelling in-flight requests.
- The package re-exports common SlimX helpers (`Message`, `Result`, `StreamEvent`,
  `CallRecord`, `image`, `document`, `audio`, `tool`) for plugin authors.
- Documentation: English and Simplified Chinese READMEs, CHANGELOG and MIT license.
- PyPI publishing workflow triggered by GitHub Releases and manual dispatch
  (Trusted Publishing by default, with a documented API-token fallback).
