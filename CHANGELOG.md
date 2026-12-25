# Changelog

## v1.0.0

First release of **fewer bits, same answers**, built on the Vizuara AI Labs
quantization accuracy-gate capstone starter (MIT).

### Fixed
- The gate no longer ships on missing, partial, impossible or non-finite evidence.
- Memory is compared with the KV cache pinned, and each stage runs in its own process.
- Hosts without a GPU report `UNSUPPORTED`; H100 hosts are recognised; `qgate-gate` imports.
- Recipes run on the current library stack, including NVFP4 on Blackwell.
- Limited tasks score a seeded random sample instead of the first rows.

### Added
- Paired evidence: answers changed, a 95% interval, a noise floor and saved outcomes.
- Unit, integration, regression and end-to-end tests with a fake GPU stack.
- CI, Pages deployment and tagged releases.
- Measured scorecards, a reproduce guide, figures and an explainer film.
