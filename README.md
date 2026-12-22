# AdaptCLIP-Reproduced: AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection

**Reproduction** of the paper [AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection](https://arxiv.org/abs/2505.09926) (AAAI 2026, [proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/42404)). This is **not** the official implementation. It is a fork of the authors' code ([gaobb/AdaptCLIP](https://github.com/gaobb/AdaptCLIP), GPL-2.0) plus a `reproduction/` folder that re-runs the paper's protocol. The authors' original README is kept as [README_original.md](README_original.md).

## Introduction
AdaptCLIP keeps a frozen CLIP ViT-L/14@336px and adds three small adapters: a *visual* adapter, a *textual* adapter and a *prompt-query* adapter. The first two are used for zero-shot detection; with a few normal images as prompts, the prompt-query adapter compares the query with aligned prompt patches and its prediction is averaged with the other two. One model is trained on one industrial dataset and then applied, without further training, to every other dataset.

In this reproduction only the evaluation protocol of the paper is re-run: the authors' released adapters are evaluated, nothing is re-trained. Status: **reproduced** (all 16 headline cells within 0.2 points of the paper).

![](figures/results.png)

## Reproduction results (paper vs reproduced)
| Dataset | Metric | Shots | Paper | Reproduced (mean ± std over seeds) | Diff |
|---|---|---|---|---|---|
| MVTec AD | I-AUROC | 0 | 93.5 | 93.5 | +0.00 |
| MVTec AD | P-AUPR | 0 | 38.3 | 38.3 | +0.00 |
| MVTec AD | I-AUROC | 1 | 94.5 | 94.53 ± 0.47 | +0.03 |
| MVTec AD | P-AUPR | 1 | 53.7 | 53.73 ± 0.92 | +0.03 |
| MVTec AD | I-AUROC | 2 | 95.7 | 95.67 ± 0.56 | -0.03 |
| MVTec AD | P-AUPR | 2 | 55.1 | 55.10 ± 0.45 | +0.00 |
| MVTec AD | I-AUROC | 4 | 96.6 | 96.60 ± 0.33 | +0.00 |
| MVTec AD | P-AUPR | 4 | 57.2 | 57.23 ± 0.82 | +0.03 |
| VisA | I-AUROC | 0 | 84.8 | 85.0 | +0.20 |
| VisA | P-AUPR | 0 | 26.1 | 26.2 | +0.10 |
| VisA | I-AUROC | 1 | 90.5 | 90.53 ± 1.14 | +0.03 |
| VisA | P-AUPR | 1 | 38.9 | 39.03 ± 0.29 | +0.13 |
| VisA | I-AUROC | 2 | 92.2 | 92.30 ± 0.64 | +0.10 |
| VisA | P-AUPR | 2 | 40.7 | 40.80 ± 0.59 | +0.10 |
| VisA | I-AUROC | 4 | 93.1 | 93.10 ± 0.22 | +0.00 |
| VisA | P-AUPR | 4 | 41.8 | 41.90 ± 0.57 | +0.10 |

Paper: AAAI 2026 Tab. 1 (image AUROC) and Tab. 2 (pixel AUPR), 1-decimal values. Reproduced: the authors' released adapters, 1-decimal values printed by the authors' evaluation code, averaged over seeds 10/20/30 (few-shot) or one run, seed 10 (zero-shot). The largest deviation is +0.20 (VisA zero-shot image AUROC); every other cell is within ±0.13.

Run records, per-seed values and every deviation from the paper's setup are in [reproduction/REPRODUCTION.md](reproduction/REPRODUCTION.md).

## Running AdaptCLIP (reproduced)

### Environment Installation
Clone the repository locally:
```
git clone https://github.com/hammadhaideer/AdaptCLIP-Reproduced.git
```

Install the required packages:
```
pip install -r requirements.txt
```
The authors pin `torch==2.7.1`. The numbers above were produced with `torch 2.5.1+cu121` (see [Deviations](reproduction/REPRODUCTION.md#deviations-from-the-authors-setup)); the installed packages are listed in [reproduction/provenance/pip_freeze.txt](reproduction/provenance/pip_freeze.txt).

### Prepare pretrained checkpoints
The adapters are released by the authors on [Hugging Face](https://huggingface.co/csgaobb/AdaptCLIP) (the repository is access-gated; request access there). Put them under `adaptclip_checkpoints/`:
```
adaptclip_checkpoints/12_4_128_train_on_mvtec_3adapters_batch8/epoch_15.pth
adaptclip_checkpoints/12_4_128_train_on_visa_3adapters_batch8/epoch_15.pth
```
SHA-256 of the files used here: [reproduction/provenance/checkpoints.sha256](reproduction/provenance/checkpoints.sha256). The OpenAI CLIP `ViT-L-14-336px.pt` weights are downloaded by the authors' code to `~/.cache/clip` (SHA-256 `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`, checked by the loader).

### Prepare data

#### MVTec AD
- Download and extract [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)

#### VisA
- Download and extract [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) together with the official 1-class split `split_csv/1cls.csv` ([instructions](https://github.com/amazon-science/spot-diff?tab=readme-ov-file#data-preparation))

Then run
```
python reproduction/scripts/prepare_data.py --mvtec /path/to/MVTec-AD --visa /path/to/VisA --out data
```
This links the category folders (no image is copied) and writes `data/mvtec/meta.json` and `data/visa/meta.json` with the authors' solvers.

#### Data format
The prepared data format should be as follows
```
data
├── mvtec
    ├── meta.json
    ├── bottle
    ├── cable
    ├── ...
├── visa
    ├── meta.json
    ├── candle
    ├── capsules
    ├── ...
```

### Run the test script
```
bash test.sh
```
MVTec AD is tested with the adapters trained on VisA and VisA with the adapters trained on MVTec AD (as in the paper). Zero-shot uses seed 10; 1/2/4-shot use seeds 10, 20 and 30. One run takes about 6-10 minutes on one A40. Afterwards
```
python reproduction/scripts/parse_logs.py
python reproduction/scripts/make_figure.py
```
aggregate the logs into `reproduction/tables/summary.csv` and `figures/results.png`.

## Common evaluation interface
`eval_protocol.py` scores any folder of query images with the frozen released AdaptCLIP adapters:
```
python eval_protocol.py --ref_dir <ref folder> --query_dir <query folder> --out_dir <out folder> \
    --category <name> --shots 1 --seed 10 --device cuda:0 --img_size 518
```
`--shots 0` is zero-shot (visual + textual adapters, `--ref_dir` ignored); `--shots K` uses K reference images from `--ref_dir` (drawn with the seed if the folder holds more) through the prompt-query adapter, as in the paper. `--category` is accepted for the common interface and unused (AdaptCLIP's prompts take no class name). `--weights {mvtec,visa}` selects the released adapters (default `mvtec`; use `visa` when you evaluate on MVTec AD) and `--ckpt_root` points to the checkpoint folder (see "Prepare pretrained checkpoints"). Queries are scored independently, so the order does not matter; labels and masks are never read. The inference logic is transcribed from the authors' `test.py` for a folder input; its output was not compared number-by-number with `test.py` on identical inputs, only checked by the tests below.

Output listing:
```
out/
├── scores.csv      filename,image_score   (higher = more anomalous)
├── maps/<stem>.npy float16 anomaly map, 518x518, higher = more anomalous
└── run_info.json   method, official repo + commit, checkpoint SHA-256, image size, shots, seed, torch/cuda versions, wall-clock time
```
Pixel maps: **yes**. Tests: `python tests/smoke_test.py --mvtec <MVTec AD root>` (1 category, 2 reference images, 10 queries, finite scores, anomalous > normal on average for 2-shot and 0-shot, same seed twice gives identical scores); the committed log is [logs/smoke_test.log](logs/smoke_test.log).

## Citation:
If you found AdaptCLIP useful, please cite the original paper (this repository only reproduces it):
```
@inproceedings{adaptclip,
  title={AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection},
  author={Gao, Bin-Bin and Zhou, Yue and Yan, Jiangtao and Cai, Yuezhi and Zhang, Weixi and Wang, Meng and Liu, Jun and Liu, Yong and Wang, Lei and Wang, Chengjie},
  booktitle={AAAI},
  year={2026}
}
```

## Acknowledgement
All credit for the method and code goes to the AdaptCLIP authors. This reproduction builds on [gaobb/AdaptCLIP](https://github.com/gaobb/AdaptCLIP), which in turn builds on [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) and [OpenAI CLIP](https://github.com/openai/CLIP). The README structure follows [UniVAD](https://github.com/FantasticGNU/UniVAD).
