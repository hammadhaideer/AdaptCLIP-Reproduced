# Data, environment and code provenance

| Item | Value |
|---|---|
| Authors' code commit | `354d9e3332ec5348b3d8e4439111d34f8e94c0a9` (gaobb/AdaptCLIP, GPL-2.0), unmodified |
| Python | 3.11.15 |
| torch / torchvision | 2.5.1+cu121 / 0.20.1+cu121 (authors pin 2.7.1 / 0.22.1) |
| numpy / pandas | 2.4.4 / 3.0.3 (authors pin 1.26.2 / 2.2.1) |
| GPU | 1 x NVIDIA A40, driver 535.288.01 |
| MVTec AD | standard release, 15 categories; test split 467 normal + 1258 anomalous = 1725 images; `data/mvtec/meta.json` SHA-256 `253b39a690c87b2fa2d18ca1708f29ac9f8e63c2d547b9e6296734a238b52315` |
| VisA | standard release with the official `split_csv/1cls.csv`, 12 categories; test split 962 normal + 1200 anomalous = 2162 images; `data/visa/meta.json` SHA-256 `238609b36f47d4a87772b90697ebdf43edb6067d81d4893008b02fc5575b8451` |
| Seeds | zero-shot: 10; 1/2/4-shot: 10, 20, 30 |
| Checkpoints | see `checkpoints.sha256`; obtained from the authors' gated Hugging Face repository (the files were downloaded earlier by the repository owner; no hash is published there, so the hashes above are of the files actually used) |

Exact commands, one per run, are in `../results/commands.tsv`; the full logs are in `../results/logs/`. Absolute server paths were replaced by `<WORK>` and the interpreter by `python` in these files; nothing else was edited.
