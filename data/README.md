# Data

This project uses the **corrected CIC-IDS2017 release** of Engelen, Rimmer and
Joosen (WTMC 2021), not the original Kaggle snapshot. The corrected release
fixes flow construction, feature extraction and ground-truth labels.

## Acquisition

| Item | Value |
| --- | --- |
| Source | https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip |
| Archive SHA256 | `4d535da19795d85376ae1397d161329e3b06fc47d9a5a68cd9be2cd7ecee0f2a` |
| Archive size | 319 MiB |
| Extract to | `data/cicids2017/` |
| Extracted size | 1.1 GiB, 5 CSV files |

```bash
mkdir -p data/raw data/cicids2017
curl -L -o data/raw/WTMC2021_dataset.zip \
  https://intrusion-detection.distrinet-research.be/WTMC2021/Dataset/dataset.zip
unzip -o data/raw/WTMC2021_dataset.zip -d data/cicids2017
make audit   # re-hashes the files and rewrites results/audit.json
```

## Files

| File | Rows | SHA256 |
| --- | --- | --- |
| `Friday-WorkingHours.csv` | 547,915 | `8bf5a79222d2a553b75fe1ee81cc3ddff89b87befaef52e62368fdb2e3a79def` |
| `Monday-WorkingHours.csv` | 371,749 | `580bc5b3a48ccaa9b61d6936bb88adb00a6a069a02c974e946bd324bc09971bc` |
| `Thursday-WorkingHours.csv` | 362,368 | `3db32a8e9a4da80aa15fd0bbf69733c8de8c6e6147fe279770eec1be6c263d65` |
| `Tuesday-WorkingHours.csv` | 322,003 | `59d60eff01526b511fa575a08a9a0e241674276adf1aa07471c947f7d733e19a` |
| `Wednesday-WorkingHours.csv` | 496,779 | `820446eb19713031827a1893871e30fb9da4c3b21ad5cd15d9a2ef6686a37583` |
| **Total** | **2,100,814** | `data/MANIFEST.sha256` |

The CSVs are not redistributed here. Download them from the authors.

## Schema

84 columns: flow identity (`Flow ID`, `Src IP`, `Src Port`, `Dst IP`,
`Dst Port`, `Protocol`, `Timestamp`), 76 numeric flow features, and `Label`.

The corrected release keeps the five-tuple and a timestamp, so group-atomic and
temporal splits can be built exactly rather than approximated.

## Label convention

`X - Attempted` marks a flow from a payload-reliant attack class that carried no
payload. Following the authors' own evaluation, this project treats attempted
flows as **BENIGN**. See `src/nids/labels.py` and `docs/PROTOCOL.md`.

25 raw labels collapse into 8 attack families plus benign traffic.
