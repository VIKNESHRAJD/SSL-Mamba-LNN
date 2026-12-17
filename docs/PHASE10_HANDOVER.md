# SSL-Mamba-LNN

Self-supervised multi-scale insider threat forecasting using Mamba-2, liquid neural networks and deep survival analysis on the CMU SEI CERT Insider Threat Test Dataset.

## Research status

Phase 10 accepted with limitations based on the executed Colab notebook. Run ID `6dff8050ff8067eed836`. All 20 recorded acceptance checks passed. Combined masked reconstruction error changed from 2.5940 to 0.7531 (70.97% reduction). This measures reconstruction, and downstream forecasting benefit remains unestablished.

## Layout

- `notebooks/` — historical phase notebooks. Use the accepted revision and checkpoint chain; some historical repairs are preserved for reproducibility.
- `src/` — project source and generated reusable modules. Source copied from Drive data directories under `src/generated/` is a reference copy; the Colab pipeline still expects its original Drive paths.
- `scripts/` — historical helpers, where available.
- `configs/` and `docs/` — research settings and documentation.

The original private Drive tree, frozen partitions, data, trained weights and acceptance checkpoints are required for the Colab pipeline. They are excluded from this repository preparation. The repository is not a standalone replay package.

## Next milestone

Phase 11, Cell 136. Preserve strict weight transfer, identical random-init comparison budgets and held-out evaluation. The T4 encoder uses local PyTorch single-block Mamba-2 SSD with ncps CfC. No prediction-quality claim has been established by the SSL experiment.

## Review

Inspect all code and configuration before committing. Notebook outputs, metadata and embedded data images are removed by the preparation utility. No licence or publication permission is implied by this repository.
