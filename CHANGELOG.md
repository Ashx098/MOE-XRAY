# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.0] - 2026-03-02

### Added
- **`classify` command** - Linear classifier to prove task separability (92.5% accuracy)
- **`validate-baselines` command** - Critical sanity check for baseline separation
- **`compare --stats` flag** - Statistical rigor (bootstrap CI, permutation, LB baseline)
- **`compare-view` command** - Interactive Streamlit comparison dashboard
- Streamlit comparison app (`viz/compare_app.py`) with 6 tabs
- `reproducibility/` folder with frozen experimental parameters
- `docs/PAPER_DRAFT.md` - Research paper draft for arXiv

### Research Results
- **Linear separability**: 92.5% ± 6.1% CV accuracy, Macro F1 = 0.93
- **Baseline validation**: Within (0.844) > LB (0.767) > Across (0.623)
- **Label shuffle control**: 21% accuracy (signal destroyed)
- **Seed stability**: 93% ± 1.3% across 5 random seeds
- **Key claim**: "Routing signatures contain linearly separable task information"

### Documentation
- Updated README.md with full results and 16 CLI commands
- Updated FULL_DOCUMENTATION.md with classifier and baseline validation
- Updated INTERPRETATION_GUIDE.md with research findings
- Updated examples/README.md with all new commands

## [0.7.0] - 2026-03-02

### Added
- Full documentation suite (README.md, docs/FULL_DOCUMENTATION.md)
- Example scripts in `examples/` directory (5 examples)
- CONTRIBUTING.md with development guidelines
- CHANGELOG.md for version tracking
- Complete pyproject.toml with classifiers and optional dependencies

### Changed
- Updated .gitignore for proper trace file handling
- Updated requirements.txt with scipy and bitsandbytes

### Research
- 80-trace experiment across 4 categories (code, math, story, factual)
- Cohen's d = 1.44 (large effect) for within-category similarity
- 6 sanity checks validated (label shuffle, equal-length, token-type, prompt vs gen, mixed-style, layer-wise)

## [0.6.0] - 2026-03-01

### Added
- Production health monitoring module (`production/`)
- `HealthReport` dataclass with collapse detection, load balance, entropy metrics
- `batch_health_summary()` for processing multiple traces
- Prometheus export format (`export_prometheus_metrics()`)
- JSON export format (`export_json_metrics()`)
- CLI commands: `health`, `batch-health`

### Changed
- Implemented core metrics stubs: `routing_entropy()`, `load_balance_gini()`, `dead_experts()`, `expert_overlap_jaccard()`

## [0.5.0] - 2026-02-28

### Added
- Sanity check analysis module (`analysis/sanity_checks.py`)
- Token length balance analysis (ANOVA)
- Token type stratification analysis
- Prompt vs generation token analysis
- Layer-wise separability analysis
- Mixed-style prompt analysis

### Changed
- Refactored `suite_analysis.py` for modularity

## [0.4.0] - 2026-02-27

### Added
- Suite analysis module (`analysis/suite_analysis.py`)
- Similarity matrix computation
- Within/across category statistics
- Hypothesis testing (t-test, Cohen's d, permutation test)
- HTML report generation with Plotly heatmaps

### Changed
- Improved routing signature normalization

## [0.3.0] - 2026-02-26

### Added
- Expert specialization analysis
- `ExpertSpecializationIndex` dataclass
- `compute_expert_specialization_index()` function
- `analyze_specialization()` function
- CLI command: `specialization`

### Changed
- Extended `RoutingSignature` with comparison methods

## [0.2.0] - 2026-02-25

### Added
- Routing stability metrics
- `RoutingStabilityResult` dataclass (hard and soft stability)
- Token-type stratified signature computation
- Split signature computation (prompt vs generation)
- CLI commands: `metrics`, `split-signatures`, `token-types`

### Changed
- Refactored routing metrics into separate module

## [0.1.0] - 2026-02-24

### Added
- Initial release
- OLMoE model adapter with routing hooks
- Routing trace generation (JSONL format)
- `RoutingSignature` dataclass (1024-dim vector)
- Basic CLI commands: `trace`, `summarize`, `view`, `compare`, `suite`, `analyze`
- Streamlit visualization dashboard
- Core types: `RoutingEvent`, `TraceMeta`, `RoutingStep`
- Trace I/O utilities (`read_trace`, `write_trace`)

### Dependencies
- torch>=2.0
- transformers>=4.40
- bitsandbytes>=0.41
- click>=8.0
- streamlit>=1.30
- plotly>=5.18

---

## Future Plans

See [PLAN.md](PLAN.md) for the strategic roadmap:

### Track A: Research Engine
- [ ] Checkpoint comparison (pre/post fine-tuning)
- [ ] Quantization effect study
- [ ] Additional MoE model support (Mixtral, Qwen-MoE)

### Track B: Production Debugger
- [ ] Real-time monitoring hooks
- [ ] Alert notification system
- [ ] Grafana dashboard templates

### Track C: Open Source Framework
- [ ] pip package on PyPI
- [ ] Additional model adapters
- [ ] API documentation with mkdocs

### Track D: Internal Infrastructure
- [ ] Before/after CPT analysis
- [ ] LoRA routing behavior
- [ ] FSDP monitoring integration

---

[0.7.0]: https://github.com/moe-xray/moe-xray/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/moe-xray/moe-xray/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/moe-xray/moe-xray/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/moe-xray/moe-xray/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/moe-xray/moe-xray/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/moe-xray/moe-xray/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/moe-xray/moe-xray/releases/tag/v0.1.0
