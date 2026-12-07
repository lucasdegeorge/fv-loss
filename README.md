<div align="center">

# Balancing Frequencies and Pixels in Flow Matching

### NeurIPS 2026

<a href="https://lucasdegeorge.github.io/">Lucas Degeorge</a><sup>*1,2,3</sup>,
<a href="https://pcouairon.github.io/">Paul Couairon</a><sup>*1</sup>,
<a href="https://arijit-hub.github.io/">Arijit Ghosh</a><sup>*1,3</sup>,
<a href="https://people.eecs.berkeley.edu/~efros/">Alexei A. Efros</a><sup>4</sup>,
<a href="https://davidpicard.github.io/">David Picard</a><sup>&dagger;3</sup>,
<a href="https://vicky.kalogeiton.info/">Vicky Kalogeiton</a><sup>&dagger;1</sup>

<sup>1</sup>LIX, École Polytechnique &nbsp;&middot;&nbsp;
<sup>2</sup>AMIAD &nbsp;&middot;&nbsp;
<sup>3</sup>LIGM, École des Ponts &nbsp;&middot;&nbsp;
<sup>4</sup>UC Berkeley

<sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Equal supervision

[![arXiv](https://img.shields.io/badge/arXiv-2609.02748-b31b1b.svg)](https://arxiv.org/abs/2609.02748)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://lucasdegeorge.github.io/projects/floss/)

</div>

---

<div align="center">

## Play the game: can you spot the two real images?

<img src="assets/teaser.jpg" width="100%" alt="Real vs. generated ImageNet samples with fv-loss">

*Mini-game: **2** of these 8 images are real ImageNet photos; the other **6** are generated in pixel space by our model trained with `fv-loss`. Check your guess at the [end of the page](#teaser-game-answers) — or play interactively on the [project page](https://lucasdegeorge.github.io/projects/floss/#game)!*

</div>

---

Official PyTorch implementation of **Balancing Frequencies and Pixels in Flow Matching** (*NeurIPS 2026*), adapted on top of the [Just image Transformer (JiT)](https://github.com/LTH14/JiT) codebase.

> **TL;DR — Learn the frequencies first, then the pixels.**
> Natural images follow a $1/f^2$ power spectrum: most signal energy lies in low frequencies, while perceptually important edges and textures occupy sparse high-frequency bands. Standard pixel-space flow matching objectives ($v$-loss) treat all spatial errors uniformly, causing low frequencies to dominate early optimization and delaying fine-detail learning.
>
> We introduce the **Focal Log-Frequency Loss (**`f-loss`**)**, which equalizes the training signal across the spectrum, and a simple sigmoid curriculum (`fv-loss`) that transitions from frequency-domain supervision early in training to pixel-space $v$-loss for late spatial refinement. It requires **no architectural changes**, acts as a drop-in replacement for flow matching losses, and **accelerates convergence by up to 40%** while improving FID and perceptual fidelity.

---

## Method

### 1. Focal Log-Frequency Loss (`f-loss`)

Given the 2D orthonormal Discrete Fourier Transform $\mathcal{F}$ of the $x$-prediction $\bm{x}_\theta$ and clean target $\bm{x}_1$, with per-frequency residual $e_{u,v} = |\mathcal{F}_\text{pred}(u,v) - \mathcal{F}_\text{target}(u,v)|$:

$$
\mathcal{L}_{f} = \sum_{u,v}\; \frac{1}{(1-t)^2} \cdot \underbrace{\frac{\mathrm{sg}(e_{u,v})}{\max_{u',v'} e_{u',v'}}}_{\text{focal weight}} \cdot \underbrace{\log(1 + e_{u,v})}_{\text{log compression}}
$$

- **Focal weight**: normalizes per-frequency residuals under a stop-gradient to redirect learning toward underrepresented frequencies.
- **Logarithmic compression**: prevents large low-frequency residuals from monopolizing the gradient, acting as a continuous generalization of a Laplacian pyramid.

### 2. Frequency-to-Pixel Curriculum (`fv-loss`)

Frequency supervision converges fastest early on, while pixel supervision excels at late-stage spatial alignment and sharp edges. We combine both with a sigmoid schedule $\lambda(s) = \sigma((s^\star - s)/\tau)$ centered at crossover step $s^\star$:

$$
\mathcal{L}_{fv}(s) = \lambda(s)\,\mathcal{L}_{f} + \big(1 - \lambda(s)\big)\,\mathcal{L}_{v}
$$

---

## Drop-in Usage (`fv_loss.py`)

[`fv_loss.py`](fv_loss.py) is completely self-contained and can be dropped into any $x$-prediction pixel-space flow matching pipeline:

```python
from fv_loss import FrequencyPixelLoss

criterion = FrequencyPixelLoss(
    loss_weight=100.0,
    alpha=1.0,
    pivot=200_000,   # step where lambda = 0.5 (200k for JiT-B/L, 350k for JiT-XL)
    tau=20_000,      # transition sharpness in steps
    t_eps=0.05,
)

# Inside your training loop:
# z = t * x + (1 - t) * e
# v = (x - z) / (1 - t).clamp_min(0.05)
# x_pred = model(z, t, labels)
out = criterion(
    {
        "out": x_pred,
        "clean_imgs": x,
        "noisy_imgs": z,
        "true_velocity": v,
        "timesteps": t,
    },
    step=global_step,
)
loss = out["loss"]
```

---

## Installation

### Dataset

Download [ImageNet](http://image-net.org/download) and place it in `${IMAGENET_PATH}` (with `train/` and `val/` subdirectories).

### Environment

We recommend using [`uv`](https://docs.astral.sh/uv/) (our Jean Zay A100 reproduction was run with `uv` using Python 3.13 and PyTorch 2.11 + CUDA 12.8):

```bash
uv sync
source .venv/bin/activate
```

Or install manually into a fresh `uv` virtual environment (adjust the CUDA index URL to match your driver):

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy scipy einops timm opencv-python pillow tensorboard \
    "git+https://github.com/LTH14/torch-fidelity.git@master"
```

For FID evaluation, this codebase uses [LTH14/torch-fidelity](https://github.com/LTH14/torch-fidelity) and reuses the exact pre-computed ImageNet reference statistics from the official [LTH14/JiT](https://github.com/LTH14/JiT) repository (`fid_stats/jit_in256_stats.npz` and `fid_stats/jit_in512_stats.npz`).

---

## Training

All training flags follow the official JiT setup (`--blr 5e-5` gives `lr = 2e-4` at effective batch size `1024`, AdamW with $\beta_1=0.9, \beta_2=0.95$, weight decay `0.0`, 5 warmup epochs, constant LR schedule, EMA decay `0.9999`).

Use `--loss_type` to switch between objectives:

- `--loss_type fv`: Scheduled frequency-to-pixel curriculum (`fv-loss`, default)
- `--loss_type f`: Pure focal log-frequency loss (`f-loss`)
- `--loss_type v`: Standard JiT pixel-space velocity loss (`v-loss`)

### JiT-B/16 on ImageNet 256×256 (320 epochs ≈ 400k steps, 8 GPUs)

```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-B/16 \
--loss_type fv \
--ffl_weight 100.0 --ffl_alpha 1.0 \
--fv_pivot 200000 --fv_tau 20000 \
--proj_dropout 0.0 \
--P_mean -0.8 --P_std 0.8 \
--img_size 256 --noise_scale 1.0 --t_eps 0.05 \
--batch_size 128 --blr 5e-5 \
--epochs 320 --warmup_epochs 5 \
--save_epochs 80,200,320 --eval_epochs 80,200,320 \
--gen_bsz 128 --num_images 50000 --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
--output_dir ${OUTPUT_DIR} --resume ${OUTPUT_DIR} \
--data_path ${IMAGENET_PATH} --online_eval
```

---

## Evaluation

Evaluate any saved checkpoint (50,000 samples, 50-step Heun ODE solver, CFG interval `[0.1, 1.0]`):

```bash
#  Evaluation (e.g., cfg=1.0 or cfg=2.9 or cfg-3.3)
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-B/16 \
--img_size 256 --noise_scale 1.0 \
--gen_bsz 256 --num_images 50000 --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
--output_dir ${CKPT_DIR} --resume ${CKPT_DIR} --checkpoint_name checkpoint-320.pth \
--data_path ${IMAGENET_PATH} --evaluate_gen
```

Evaluation metrics are printed to stdout and appended to `${CKPT_DIR}/eval_metrics.jsonl`.

---

## Verified Results (JiT-B/16 on ImageNet 256×256)

FID-50K reproduced with this repository on 8× A100 GPUs (50-step Heun sampler, CFG interval `[0.1, 1.0]`):

<table>
  <thead>
    <tr>
      <th rowspan="2" align="center">Epochs</th>
      <th colspan="2" align="center">FID (w/o CFG) &darr;</th>
      <th colspan="3" align="center">FID (w/ CFG) &darr;</th>
    </tr>
    <tr>
      <th align="center">Paper</th>
      <th align="center">Repo</th>
      <th align="center">Paper</th>
      <th align="center">Repo</th>
      <th align="center">CFG weight</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>80</b></td>
      <td align="center">42.63</td>
      <td align="center">42.38</td>
      <td align="center">7.05</td>
      <td align="center">6.80</td>
      <td align="center">3.4</td>
    </tr>
    <tr>
      <td align="center"><b>200</b></td>
      <td align="center">30.17</td>
      <td align="center">31.00</td>
      <td align="center">4.20</td>
      <td align="center">4.37</td>
      <td align="center">3.3</td>
    </tr>
    <tr>
      <td align="center"><b>320</b></td>
      <td align="center">26.86</td>
      <td align="center">27.25</td>
      <td align="center">3.95</td>
      <td align="center">3.88</td>
      <td align="center">2.9</td>
    </tr>
  </tbody>
</table>

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{degeorge2026balancing,
  title     = {Balancing Frequencies and Pixels in Flow Matching},
  author    = {Degeorge, Lucas and Couairon, Paul and Ghosh, Arijit and
               Efros, Alexei A. and Picard, David and Kalogeiton, Vicky},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Acknowledgements

This codebase is built on top of [LTH14/JiT](https://github.com/LTH14/JiT). This work was supported by a Hi!Paris grant, two Hi!Paris chairs for A. A. Efros and V. Kalogeiton, the ANR/France 2030 program (ANR-23-IACL-0005), ANR project SHARP (ANR-23-PEIA-0008, PEPR IA), and HPC resources of IDRIS/GENCI.

---

### Teaser Game Answers

<details>
<summary>Click to reveal which two images are real</summary>

The two real ImageNet photos are:
- **Top row, 3rd from left** (tiger)
- **Bottom row, 3rd from left** (magpie)

The other six images are generated in pixel space by our model trained with `fv-loss`.

</details>
