"""Common evaluation entry point of the *-Reproduced repositories (AdaptCLIP, AAAI 2026).

Runs the authors' frozen AdaptCLIP inference (code path of test.py, unchanged logic) on a folder of query images:
  out_dir/scores.csv        filename,image_score       (higher = more anomalous)
  out_dir/maps/<stem>.npy   float16 anomaly map        (higher = more anomalous; the caller resizes it)
  out_dir/run_info.json     method, official repo + commit, checkpoint SHA-256, image size, shots, seed, versions, wall-clock time

--shots 0 = zero-shot (visual + textual adapters, --ref_dir ignored); --shots K>0 = K reference images from --ref_dir
(if the folder holds more than K, K are drawn with the seed) and the prompt-query adapter is used as in the paper.
--category is unused: the learned prompts do not take a class name. Queries are scored independently (no order effect).
Frozen released adapters only; no tuning; labels/masks are never read.

example:
  python eval_protocol.py --ref_dir R --query_dir Q --out_dir out --category screw --shots 1 --seed 10 --device cuda:0 --img_size 518
"""
import argparse, csv, hashlib, json, os, random, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--ref_dir", default=None); ap.add_argument("--query_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--category", default="", help="unused"); ap.add_argument("--shots", type=int, default=0)
ap.add_argument("--seed", type=int, default=10); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--img_size", type=int, default=518, help="native size of the method")
ap.add_argument("--weights", choices=["mvtec", "visa"], default="mvtec",
                help="released adapters trained on this dataset; pick the one NOT trained on the data you evaluate")
ap.add_argument("--ckpt_root", default="./adaptclip_checkpoints")
a = ap.parse_args()
t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)

import numpy as np, torch
from PIL import Image
from scipy.ndimage import gaussian_filter
import adaptcliplib
from adaptcliplib import PQAdapter, TextualAdapter, VisualAdapter, fusion_fun
from tools import get_transform, setup_seed

N_CTX, VL_RED, PQ_MID, SIGMA, FEATS, FUSION = 12, 4, 128, 4, [6, 12, 18, 24], "average_mean"  # defaults of scripts/test_adaptclip.sh
DPAM, PATCH, DIM = 20, 14, 768
ckpt = os.path.join(a.ckpt_root, f"{N_CTX}_{VL_RED}_{PQ_MID}_train_on_{a.weights}_3adapters_batch8", "epoch_15.pth")
exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def git(*x):
    try: return subprocess.check_output(["git", "-C", here, *x], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return "unknown"

setup_seed(a.seed)
device = a.device if torch.cuda.is_available() else "cpu"
if device.startswith("cuda"):
    torch.cuda.set_device(torch.device(device))  # the authors' modules use the current CUDA device for some tensors
model, _ = adaptcliplib.load("ViT-L/14@336px", device=device)
model.visual.DAPM_replace(DPAM_layer=DPAM)
preprocess, _ = get_transform(image_size=a.img_size)
textual = TextualAdapter(model.to("cpu"), a.img_size, N_CTX)
visual = VisualAdapter(a.img_size, PATCH, input_dim=DIM, reduction=VL_RED)
pq = PQAdapter(a.img_size, PATCH, context=True, input_dim=DIM, mid_dim=PQ_MID, layers_num=len(FEATS))
sd = torch.load(ckpt, map_location="cpu")
textual.load_state_dict(sd["textual_learner"]); visual.load_state_dict(sd["visual_learner"]); pq.load_state_dict(sd["pq_learner"])
for m in (model, textual, visual, pq):
    m.to(device).eval()
textual.prepare_static_text_feature(model)
static_text = textual.static_text_features
learned_prompts, tokenized = textual()
with torch.no_grad():
    learned_text = model.encode_text_learn(learned_prompts, tokenized).float()
load = lambda p: preprocess(Image.open(p).convert("RGB"))

K = a.shots
if K > 0:
    refs = sorted(f for f in os.listdir(a.ref_dir) if f.lower().endswith(exts))
    if len(refs) < K:
        sys.exit(f"--shots {K} but only {len(refs)} reference images in {a.ref_dir}")
    refs = sorted(random.Random(a.seed).sample(refs, K)) if len(refs) > K else refs
    with torch.no_grad():
        rimg, rpatch = model.encode_image(torch.stack([load(os.path.join(a.ref_dir, f)) for f in refs]).to(device), FEATS, DPAM_layer=DPAM)

names = sorted(f for f in os.listdir(a.query_dir) if f.lower().endswith(exts))
if not names:
    sys.exit(f"no images in {a.query_dir}")
os.makedirs(os.path.join(a.out_dir, "maps"), exist_ok=True)
rows = []
for i in range(0, len(names), 8):
    batch = names[i:i + 8]; B = len(batch)
    q = torch.stack([load(os.path.join(a.query_dir, f)) for f in batch]).to(device)
    with torch.no_grad():
        qf, qp = model.encode_image(q, FEATS, DPAM_layer=DPAM)
        gl_v, lm_v = visual(qf, qp, static_text); lm_v = lm_v[:, 1].detach(); g_v = gl_v.softmax(-1)[:, 1].detach()
        gl_t, lm_t = textual.compute_global_local_score(qf, qp, learned_text); lm_t = lm_t[:, 1].detach(); g_t = gl_t.softmax(-1)[:, 1].detach()
        if K > 0:
            pimg = rimg.unsqueeze(0).expand(B, *rimg.shape)                      # B*S*D
            ppatch = [p.unsqueeze(0).expand(B, *p.shape) for p in rpatch]       # B*S*L*D
            g_pq_logit, lm_pq_list, align_list = pq(qf, qp, pimg, ppatch)
            lm_pq = torch.cat([x[:, 1].unsqueeze(1) for x in lm_pq_list], dim=1).mean(dim=1).detach()
            align = fusion_fun(align_list, fusion_type="harmonic_mean")[:, 0]
            if isinstance(g_pq_logit, list):
                g_pq = torch.cat([x.softmax(-1).unsqueeze(-1) for x in g_pq_logit], dim=-1).mean(dim=-1)[:, 1].detach()
            else:
                g_pq = g_pq_logit.softmax(-1)[:, 1].detach()
            pmap = fusion_fun([fusion_fun([lm_v, lm_t, lm_pq], fusion_type=FUSION), align], fusion_type="harmonic_mean")
        else:
            pmap = fusion_fun([lm_v, lm_t], fusion_type=FUSION)
        pmap = torch.stack([torch.from_numpy(gaussian_filter(m, sigma=SIGMA)) for m in pmap.cpu()], dim=0).to(device)
        mx = pmap.view(B, -1).max(dim=1)[0]
        if K > 0:
            score = fusion_fun([fusion_fun([g_v, g_t, g_pq], fusion_type=FUSION), mx], fusion_type="harmonic_mean")
        else:
            score = fusion_fun([g_v, g_t, mx], fusion_type=FUSION)
        pmap = torch.nan_to_num(pmap, nan=0.0, posinf=0.0, neginf=0.0); score = torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
    for f, m, s in zip(batch, pmap.cpu().numpy(), score.cpu().numpy()):
        np.save(os.path.join(a.out_dir, "maps", os.path.splitext(f)[0] + ".npy"), m.astype(np.float16))
        rows.append((f, float(s)))
rows.sort()
with open(os.path.join(a.out_dir, "scores.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "image_score"]); w.writerows(rows)
json.dump({"method": "AdaptCLIP (AAAI 2026)", "official_repo": "https://github.com/gaobb/AdaptCLIP", "official_commit": "354d9e3332ec5348b3d8e4439111d34f8e94c0a9",
           "reproduction_repo_commit": git("rev-parse", "HEAD"), "checkpoints": {os.path.relpath(ckpt, a.ckpt_root): sha(ckpt)}, "img_size": a.img_size,
           "shots": K, "ref_images": refs if K > 0 else [], "seed": a.seed, "n_queries": len(rows), "device": a.device, "torch": torch.__version__,
           "cuda": torch.version.cuda, "pixel_maps": True, "wall_clock_seconds": round(time.time() - t0, 1)}, open(os.path.join(a.out_dir, "run_info.json"), "w"), indent=1)
print(f"wrote {len(rows)} scores and maps to {a.out_dir}")
