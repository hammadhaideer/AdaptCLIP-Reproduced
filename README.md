<h1 align="center">AdaptCLIP-Reproduced</h1>
<h3 align="center">Reproduced: "AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection" (AAAI 2026)</h3>

<p align="center">
  <a href="https://ojs.aaai.org/index.php/AAAI/article/view/42404"><img src="https://img.shields.io/badge/AAAI-2026-blue.svg" alt="AAAI 2026"></a>
  <a href="https://arxiv.org/abs/2505.09926"><img src="https://img.shields.io/badge/arXiv-2505.09926-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/gaobb/AdaptCLIP"><img src="https://img.shields.io/badge/official%20code-gaobb%2FAdaptCLIP-black.svg" alt="official code"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--2.0-green.svg" alt="GPL-2.0"></a>
  <img src="https://img.shields.io/badge/status-reproduced-brightgreen.svg" alt="status">
</p>

> **This is a REPRODUCTION (AdaptCLIP, reproduced).** It is not the authors' repository and not the original paper's release; it re-runs the paper's protocol and reports paper-vs-reproduced numbers.

This repository is a **fork of the authors' official code** ([gaobb/AdaptCLIP](https://github.com/gaobb/AdaptCLIP), GPL-2.0). All model code, training code and pretrained adapters belong to the original authors; their untouched README is kept as [`README_original.md`](README_original.md). Everything added by this reproduction lives in [`reproduction/`](reproduction/).

<p align="center">
  <img src="reproduction/figures/results.png" width="95%">
</p>

## News
- **[2026-12-22]** Zero-shot and 1/2/4-shot protocol of AdaptCLIP (Tab. 1 and Tab. 2 of the paper) re-run on MVTec AD and VisA with the authors' released adapters. See [`reproduction/REPRODUCTION.md`](reproduction/REPRODUCTION.md).

## Introduction
AdaptCLIP keeps a frozen CLIP ViT-L/14@336px and adds three small adapters: a *visual* adapter, a *textual* adapter and a *prompt-query* adapter. The first two are used for zero-shot detection; with a few normal images as prompts, the prompt-query adapter compares the query with aligned prompt patches (context plus residual) and its prediction is averaged with the other two. One model is trained on one industrial dataset and then applied, without further training, to every other dataset. Only the evaluation protocol of the paper is reproduced here: the released checkpoints are evaluated, nothing is re-trained.

## Reproduction summary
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


Paper: AAAI 2026 Tab. 1 (image AUROC) and Tab. 2 (pixel AUPR), 1-decimal values. Reproduced: released adapters, 1-decimal values printed by the authors' evaluation code, averaged over seeds 10/20/30 (few-shot) or one run, seed 10 (zero-shot). The largest deviation is +0.20 (VisA zero-shot image AUROC); every other cell is within ±0.13.


Per-category numbers, run records and every deviation from the paper's setup are in [`reproduction/REPRODUCTION.md`](reproduction/REPRODUCTION.md).

## Running AdaptCLIP

### Environment installation
```
git clone https://github.com/hammadhaideer/AdaptCLIP-Reproduced.git
cd AdaptCLIP-Reproduced
pip install -r requirements.txt
```
The authors pin `torch==2.7.1`. The numbers above were produced with `torch 2.5.1+cu121` (see [Deviations](reproduction/REPRODUCTION.md#deviations-from-the-authors-setup)); the full list of installed packages is in [`reproduction/provenance/pip_freeze.txt`](reproduction/provenance/pip_freeze.txt).

### Prepare pretrained checkpoints
The adapters are released by the authors on [Hugging Face](https://huggingface.co/csgaobb/AdaptCLIP) (the repository is access-gated, request access there). Put them under `adaptclip_checkpoints/`:
```
adaptclip_checkpoints/12_4_128_train_on_mvtec_3adapters_batch8/epoch_15.pth
adaptclip_checkpoints/12_4_128_train_on_visa_3adapters_batch8/epoch_15.pth
```
SHA-256 of the files used here: see [`reproduction/provenance/checkpoints.sha256`](reproduction/provenance/checkpoints.sha256). The OpenAI CLIP `ViT-L-14-336px.pt` weights are downloaded by the authors' code to `~/.cache/clip` (SHA-256 `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`, checked by the loader).

### Prepare data
Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) (with the official `split_csv/1cls.csv`), then
```
python reproduction/scripts/prepare_data.py --mvtec /path/to/MVTec-AD --visa /path/to/VisA --out data
```
This links the category folders (no image is copied) and writes `data/mvtec/meta.json` and `data/visa/meta.json` with the authors' solvers.

### Run the protocol
```
GPU=0 DATA_ROOT=./data CKPT_ROOT=./adaptclip_checkpoints bash reproduction/scripts/run_reproduction.sh
python reproduction/scripts/parse_logs.py
python reproduction/scripts/make_figure.py
```
MVTec AD is tested with the adapters trained on VisA, VisA with the adapters trained on MVTec AD (as in the paper). Zero-shot uses seed 10; 1/2/4-shot use seeds 10, 20 and 30. One run takes about 6-10 minutes on one A40 (training-free inference plus per-category evaluation).

## Citation
If you use this method, please cite the original paper:
```
@inproceedings{adaptclip,
  title={AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection},
  author={Gao, Bin-Bin and Zhou, Yue and Yan, Jiangtao and Cai, Yuezhi and Zhang, Weixi and Wang, Meng and Liu, Jun and Liu, Yong and Wang, Lei and Wang, Chengjie},
  booktitle={AAAI},
  year={2026}
}
```

## Acknowledgement
All credit for the method and code goes to the AdaptCLIP authors. This reproduction builds on [gaobb/AdaptCLIP](https://github.com/gaobb/AdaptCLIP), which in turn builds on [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) and [OpenAI CLIP](https://github.com/openai/CLIP). The repository layout follows [UniVAD](https://github.com/FantasticGNU/UniVAD).
