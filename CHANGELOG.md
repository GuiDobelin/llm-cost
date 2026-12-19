# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-19

### Added

- Batch API discount: `estimate_cost(..., batch=True)` and `--batch` on `estimate` and
  `compare` (50% off every token type, stacked with cache and long-context pricing).
- 1-hour prompt-cache writes: `estimate_cost(..., cache_ttl="1h")`, `--cache-ttl 1h`, the
  optional `cache_write_1h` price field (default 2x input) and a `write 1h/1M` column in
  `llm-cost models`.
- `examples/budget_batch_job.py`: price a JSONL file of prompts on demand vs. batch, per model.

### Fixed

- `--exact` no longer sends empty or whitespace-only text to the token counting API (which
  rejects it); it now fails with a clear error.
- Price files reject blank model names instead of loading an unusable entry.

## [0.1.0] - 2026-10-28

### Added

- Bundled first-party Anthropic API prices (as of 2026-10-06), including prompt-cache and
  long-context tier pricing.
- JSON price files to add other providers or override prices (`load_prices`, `--prices`).
- `estimate_cost()` with an exact `Decimal` breakdown, and `estimate_tokens()` for offline estimates.
- Exact token counts for Claude models with `count_tokens_anthropic()` (optional `anthropic` extra).
- CLI: `llm-cost models`, `llm-cost estimate` and `llm-cost compare`, all with `--json`.

[Unreleased]: https://github.com/GuiDobelin/llm-cost/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/GuiDobelin/llm-cost/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/GuiDobelin/llm-cost/releases/tag/v0.1.0
