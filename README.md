# VisionInspect

Fabric defect detection, localization and inspection for continuous textile footage, built to the
[implementation specification](docs/spec/VisionInspect_Implementation_Specification_Hybrid_Compute.pdf).

**Early stage.** The data index, proposed split, AUPRO metric and localization code exist. No model
has been trained yet. See [STATUS.md](STATUS.md).

## Setup

```bash
make setup      # needs uv
make test
make inventory  # indexes the dataset remotely, about 14 MB of traffic
make split      # writes the manifest and the proposed split
```

`scripts/download.py --dest DIR` fetches the full 9.2 GB archive and verifies its MD5.

## Data

TSFabrics, Ni et al. (2026), CC BY 4.0,
[doi:10.6084/m9.figshare.29573381](https://doi.org/10.6084/m9.figshare.29573381). Known annotation
problems are listed in [reports/data_qa](reports/data_qa/README.md).
