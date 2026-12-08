# PixelRL-SR+: Pixel-wise Reinforcement Learning for Image Super-Resolution with Transformer Actions

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Trained on Lightning AI](https://img.shields.io/badge/Trained_on-Lightning_AI_(T4)-792EE5?logo=lightning&logoColor=white)](https://lightning.ai/cristy17001/studios/tsi-project)
[![Based on](https://img.shields.io/badge/Based_on-Nhat--Thanh%2FPixelRL--SR-purple)](https://github.com/Nhat-Thanh/PixelRL-SR)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A PyTorch reimplementation and extension of **Multi-Step Reinforcement Learning for Single Image Super-Resolution**. A reinforcement learning agent looks at an upscaled image and picks an action **for every pixel**: either a small intensity nudge or "use the output of this super-resolution network here". Over 5 steps it builds a final image that mixes the strengths of several SR models.

This project started from [Nhat-Thanh's PixelRL-SR](https://github.com/Nhat-Thanh/PixelRL-SR), which uses only lightweight CNNs as actions. **Our main contribution was adding two state-of-the-art Transformer SR models, [SwinIR](https://github.com/JingyunLiang/SwinIR) and [SwinFIR](https://github.com/Zdafeng/SwinFIR), to the agent's action space.** That meant connecting them to a pipeline built around a different colour space, value range and input size. We then retrained the agent for ×2, ×3 and ×4 and evaluated it on four standard benchmarks.

> Developed as a university project for the **TSI** course.

<p align="center">
  <img src="README/bicubic_test1.png" width="260" alt="Bicubic"/>
  <img src="README/sr_test1.png" width="260" alt="PixelRL-SR"/>
  <img src="README/hr_test1.png" width="260" alt="Ground truth"/>
  <br/>
  <sub><b>Set5 "baby" (×2):</b> Bicubic (left) · PixelRL-SR, ours (center) · Ground truth (right)</sub>
</p>

---

## Table of Contents

1. [Highlights](#highlights)
2. [Background](#background)
3. [How It Works](#how-it-works)
4. [What We Changed](#what-we-changed)
5. [Training](#training)
6. [Results](#results)
7. [Analysis and Discussion](#analysis-and-discussion)
8. [Known Limitations and Future Work](#known-limitations-and-future-work)
9. [Repository Structure](#repository-structure)
10. [Getting Started](#getting-started)
11. [What I Learned](#what-i-learned)
12. [References and Credits](#references-and-credits)

---

## Highlights

- **Pixel-wise A3C agent** (PixelRL). Every pixel is its own agent with a shared fully convolutional policy and value network, plus a **ConvGRU** memory that carries context between steps.
- **Mixed action space: CNN and Transformer.** There are 7 actions: 3 intensity moves, 2 CNNs (ESPCN, FSRCNN) and 2 Swin Transformers (SwinIR, SwinFIR).
- **Pre-processing bridge for the Transformers.** It converts between colour spaces (YCbCr ↔ RGB), rescales values ([0,1] ↔ [0,255]), pads each input to the model's attention window size (8 or 12) and crops the output back afterwards.
- **Models for three scales** (×2, ×3, ×4), trained on a cloud **NVIDIA T4** (about 16 GPU-hours in total).
- **Evaluation on Set5, Set14, BSD100 and Urban100**, selectable from a single CLI flag.
- **Action-map visualisation.** You can see which action the agent chose for each pixel at each step.

---

## Background

**Single Image Super-Resolution (SISR)** means rebuilding a high-resolution (HR) image from one low-resolution (LR) input. Most methods are a single feed-forward network such as SRCNN, ESPCN, EDSR or SwinIR. Each of these architectures has strengths and weaknesses: some handle smooth regions well and others handle edges or textures better.

The paper [*Multi-Step Reinforcement Learning for Single Image Super-Resolution*](https://paperswithcode.com/paper/multi-step-reinforcement-learning-for-single) treats SR as a **sequence of local decisions**. It builds on [PixelRL](https://arxiv.org/abs/1912.07190) (Furuta et al.), where each pixel has an agent that chooses from a set of image-processing operations. If some of those operations are whole SR networks, the agent can learn **which network to trust in which region**, and can refine the result step by step.

The original paper uses EDSR and ESRGAN as actions. Nhat-Thanh's reimplementation uses SRCNN, VDSR, ESPCN and FSRCNN. We wanted to know whether adding **modern Transformer-based SR models**, which were near the top of the SR leaderboards, would let the agent get past what the CNN-only version could reach.

---

## How It Works

### 1. Environment and state

```
LR image ──► Gaussian blur ──► Bicubic upscale ──► initial SR estimate (YCbCr, [0,1])
                                                         │
                         ┌───────────────────────────────┘
                         ▼
   State tensor = [ current SR image (3 ch) | ConvGRU hidden state (64 ch) ]
```

At each of the **t_max = 5** steps, the agent sees the current SR estimate together with its own recurrent memory. It then outputs an action for **every pixel**.

### 2. Action space

| Index | Action | Type | Map colour |
|:-:|---|---|:-:|
| 0 | pixel value −1 | intensity move | ⬛ black |
| 1 | do nothing | intensity move | ⬜ white |
| 2 | pixel value +1 | intensity move | 🟥 red |
| 3 | [ESPCN](https://github.com/Nhat-Thanh/ESPCN-Pytorch) | CNN (sub-pixel conv) | 🟩 lime |
| 4 | [SwinFIR](https://github.com/Zdafeng/SwinFIR) | Transformer *(new)* | 🟦 blue |
| 5 | [FSRCNN](https://github.com/Nhat-Thanh/FSRCNN-Pytorch) | CNN | 🟨 yellow |
| 6 | [SwinIR](https://github.com/JingyunLiang/SwinIR) | Transformer *(new)* | 🩵 cyan |

When the agent picks an SR-network action for a pixel, that pixel's value is replaced by the network's prediction from the **original LR image** (see [State.py](State.py)). Each network is run at most once per step, and only when at least one pixel selected it.

### 3. Network ([neuralnet.py](neuralnet.py) → `PixelRL_model`)

```
input (3ch) ─► Conv3×3 ─► DilConv(d=2) ─► DilConv(d=3) ─► DilConv(d=4)   ← shared trunk
                                                   │
                     ┌─────────────────────────────┴───────────────────────┐
                     ▼                                                     ▼
        DilConv(d=3) ─► DilConv(d=2)                          DilConv(d=3) ─► DilConv(d=2)
                     │                                                     │
         ConvGRU (uses hidden state h_{t-1})                         Conv ─► V(s)  (value map)
                     │
             Conv ─► π(a|s)  (7-way policy per pixel)
```

- **Dilated convolutions** give each pixel a large receptive field without any pooling, so the output stays at full resolution.
- The **ConvGRU** in the policy branch lets the agent remember what it did in earlier steps.
- A learnable **33×33 reward-map convolution** (`conv_R`) spreads the discounted return to neighbouring pixels. This is the "Reward Map Convolution" from PixelRL.

### 4. Learning algorithm ([model.py](model.py) → `PixelWiseA3C_InnerState_ConvR`)

- **Reward:** for each pixel, how much the squared error on the **Y (luminance) channel** went down at this step:

  $$r_t = (I_{HR} - I_{t-1})^2 - (I_{HR} - I_t)^2$$

- **Return with reward-map convolution:** $R_t = \text{conv}_R(\gamma R_{t+1}) + r_t$
- **Loss:** the advantage actor-critic objective with an entropy bonus:

  $$\mathcal{L} = -\log\pi(a_t|s_t)\,(R_t - V(s_t)) - \beta\,H(\pi) + \tfrac{1}{2}(R_t - V(s_t))^2$$

- **Hyper-parameters:** γ = 0.95, β = 0.01, t_max = 5, Adam (lr = 1e-3), batch size 64.

---

## What We Changed

Compared with the [upstream implementation](https://github.com/Nhat-Thanh/PixelRL-SR):

### Swapped the action models
SRCNN and VDSR came out of the action space (the code is still there but commented out in [State.py](State.py)). **SwinFIR** and **SwinIR-M** (classical-SR variant, 6 RSTB blocks, embed dim 180) took their place, with pretrained weights for each scale in [sr_weight/](sr_weight/).

> **Note:** the three SwinFIR checkpoints (`SwinFIR_SRx2/3/4.pth`, about 100 MB each) are not stored in this repository because they exceed GitHub's file-size limit. Download them from the [official SwinFIR release](https://github.com/Zdafeng/SwinFIR) and place them in `sr_weight/x2`, `x3` and `x4` before running the Transformer actions.

### Connected the Transformers to the RL pipeline
The RL environment stores images as normalised **YCbCr tensors in [0, 1]**. The Swin models expect **RGB in [0, 255]**, at a size that divides evenly into their attention windows. For each Transformer action, [State.py](State.py) does the following:

1. **Pads** the LR input to a multiple of the window size. SwinFIR (window 12) uses replicate padding. SwinIR (window 8) uses mirror (flip) padding, matching each model's official inference code.
2. **Converts** YCbCr [0,1] → [0,255] → RGB.
3. Runs the model on the GPU.
4. **Crops** the output back to `H·scale × W·scale`, clamps it to [0,255] and quantises it to `uint8`.
5. **Converts** RGB → YCbCr → [0,1], so the result can be swapped in pixel by pixel next to the CNN outputs.

Getting this right took a lot of debugging. Padding errors, channel-order mismatches and value-range errors don't crash anything; they just quietly lower PSNR.

### Other changes
- Vendored the **SwinFIR architecture** ([swinfir/archs/](swinfir/archs/)) and put the **SwinIR architecture** in [neuralnet.py](neuralnet.py).
- Added a `--test-set` option to [test.py](test.py) to choose **SET5 / SET14 / BSD100 / URBAN100**, and added all four benchmarks under [dataset/test/](dataset/test/).
- Made all weight loading use `torch.load(..., weights_only=True)`, which is safe and works with PyTorch ≥ 2.4.
- Fixed random seeds in testing so results are reproducible.
- Trained on **Lightning AI** instead of Google Colab. Checkpoints include the optimizer state, so training can resume across session limits.

---

## Training

| | |
|---|---|
| **Train set** | T91 + General100 + BSD200 |
| **Validation set** | Set14 |
| **Test sets** | Set5, Set14, BSD100, Urban100 |
| **Patch size** | 60×60 HR crops (LR = 60 / scale) |
| **Degradation** | Gaussian blur (σ = 0.55) → bicubic downscale |
| **Hardware** | 1× NVIDIA T4 on [Lightning AI](https://lightning.ai/cristy17001/studios/tsi-project) |

The training patches are extracted once and cached as `.npy` files in `dataset/`. After that, [utils/dataset.py](utils/dataset.py) serves shuffled mini-batches from the cache.

| Model | Steps | Training time |
|---|:-:|:-:|
| [PixelRL_SR-x2.pt](checkpoint/x2/PixelRL_SR-x2.pt) | 2000 | ~7 h 30 min |
| [PixelRL_SR-x3.pt](checkpoint/x3/PixelRL_SR-x3.pt) | 2000 | ~4 h 15 min |
| [PixelRL_SR-x4.pt](checkpoint/x4/PixelRL_SR-x4.pt) | 2000 | ~4 h |

The Transformer forward passes are the main cost. Each training step can run SwinIR and SwinFIR up to 5 times on a batch of 64 patches.

---

## Results

The table shows average **PSNR (dB)** on the Y channel. **Bold** marks the best value in each row.

| Dataset | Scale | Bicubic | ESPCN | FSRCNN | SwinIR\* | SwinFIR\* | PixelRL-SR (upstream) | **PixelRL-SR (ours)** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **Set5** | ×2 | 32.0500 | 38.2830 | 38.7593 | 38.42 | 38.67 | 38.7633 | **38.7848** |
| | ×3 | 28.8415 | 34.6919 | 34.5420 | 34.97 | **35.16** | 34.6914 | 34.6919 |
| | ×4 | 26.8905 | 32.0646 | 31.9589 | 32.92 | **33.20** | 32.0646 | 32.0646 |
| **Set14** | ×2 | 28.5027 | 34.4974 | 34.5086 | 34.46 | **34.94** | 34.4900 | 34.5005 |
| | ×3 | 25.8909 | 31.3246 | 31.2409 | 30.93 | 31.25 | **31.3248** | 31.3246 |
| | ×4 | 24.3709 | 29.2934 | 29.3272 | 29.09 | 29.36 | 29.3933 | **29.3934** |
| **BSD100** | ×2 | 28.3979 | 34.3377 | **34.4503** | 32.53 | 32.66 | 34.4501 | 34.4480 |
| | ×3 | 25.9977 | 31.3524 | 31.2723 | 29.46 | 29.56 | **31.3525** | 31.3524 |
| | ×4 | 24.7431 | **29.7331** | 29.6845 | 27.92 | 28.03 | **29.7331** | **29.7331** |
| **Urban100** | ×2 | 25.3959 | 31.6791 | 31.6858 | 33.81 | **34.59** | 31.6963 | 31.6863 |
| | ×4 | 21.8013 | 27.0724 | 27.0038 | 27.45 | **28.14** | 27.0724 | 27.0724 |

<sub>\* The SwinIR and SwinFIR columns are the figures **reported in their original papers** (2-decimal precision). They were not measured with this project's degradation and evaluation pipeline, so compare them with the other columns with care. There are no Urban100 ×3 images in this repository.</sub>

### Visual comparisons (×2)

| Bicubic | PixelRL-SR (ours) | Ground truth |
|:-:|:-:|:-:|
| <img src="README/bicubic_test2.png" width="250"/> | <img src="README/sr_test2.png" width="250"/> | <img src="README/hr_test2.png" width="250"/> |
| <img src="README/bicubic_test3.png" width="250"/> | <img src="README/sr_test3.png" width="250"/> | <img src="README/hr_test3.png" width="250"/> |

<sub>Top: Urban100 img_005 (building). Bottom: Set14 img_008 (person).</sub>

### What the agent actually does: action maps

`demo.py --draw-action-map=1` saves the action chosen for each pixel at each step. Here is the breakdown for the ×2 demo image:

| Step | ESPCN 🟩 | SwinFIR 🟦 | SwinIR 🩵 | Other |
|:-:|:-:|:-:|:-:|:-:|
| 0 | **100 %** | – | – | – |
| 1 | 4.0 % | 10.6 % | **85.3 %** | – |
| 2–4 | 3.6 % | 10.3 % | **86.1 %** | – |

<p align="center">
  <img src="action_maps/step_0.png" width="150"/>
  <img src="action_maps/step_1.png" width="150"/>
  <img src="action_maps/step_2.png" width="150"/>
  <img src="action_maps/step_3.png" width="150"/>
  <img src="action_maps/step_4.png" width="150"/>
  <br/><sub>Action maps for steps 0 → 4</sub>
</p>

On this image, the agent learned a two-phase strategy. In step 0 it replaces the whole bicubic estimate with ESPCN. From step 1 on, it switches most pixels to **SwinIR** and a smaller share to **SwinFIR**, leaving ESPCN in a few places. After step 1 the policy is almost stable. The pixel-intensity actions (±1) are never chosen.

---

## Analysis and Discussion

This section reviews the results critically.

**1. Our model improves on the upstream PixelRL-SR on some rows, by small margins.**
It sets the best result in this pipeline on **Set5 ×2 (38.78 dB, +0.02 dB)** and **Set14 ×4**, and is essentially tied elsewhere. On BSD100 ×2 and Urban100 ×2 it is slightly worse than the upstream model.

**2. On many benchmarks the policy reduces to "always use ESPCN".**
Several of our scores match ESPCN exactly to four decimals (Set5 ×3/×4, BSD100 ×3/×4, Urban100 ×4). The test logs confirm this: for BSD100 ×4, every step on every image picked ESPCN. The demo action maps show the agent *can* choose the Transformers, but on many test images it doesn't.

**3. Why the Transformers didn't produce bigger gains.** We identified several likely causes:
- **Different training conditions.** SwinIR and SwinFIR were pretrained on clean bicubic degradation (DIV2K/DF2K). Our pipeline adds Gaussian blur first, with σ = 0.55 during training and σ = 0.2–0.3 at test time. The Transformers may be less robust to this blur than the small CNNs.
- **Loss from conversions.** Every Transformer output is quantised to `uint8` and converted RGB → YCbCr. That adds rounding error, while the CNN outputs stay in floating point.
- **Small patches.** The agent trains on 60×60 HR patches, so the LR inputs are only 15–30 px. Each one gets padded up to a handful of attention windows, which is far from how the Swin models are normally used.
- **Short training.** 2000 steps per scale, limited by the GPU budget, is probably not enough for the policy to learn the less obvious cases where a Transformer wins.

**4. The baseline comparison needs care.** The SwinIR and SwinFIR numbers in the table come from their papers, not from our pipeline. That explains, for example, why they appear *worse* than ESPCN on BSD100. A fair comparison would run every model through the same degradation and evaluation code.

---

## Known Limitations and Future Work

- [ ] **Fair baselines.** Evaluate SwinIR and SwinFIR on their own with `test.py`'s degradation pipeline.
- [ ] **Batch-wise intensity moves.** In `State.step`, `moved_image[:, i] += move[0]` applies the *first* sample's ±1 action map to every image in the batch. This doesn't matter at inference time (batch = 1), but it adds noise to training.
- [ ] **Matching degradation.** Fine-tune the Swin models on the blur + bicubic degradation, or use the same σ in training and testing.
- [ ] **Faster training.** Cache the outputs of the frozen SR networks for each training patch, because they don't depend on the policy. That would remove almost all of the Transformer cost from training.
- [ ] **Cleaner outputs.** Remove the per-step `print` debugging in `State.step`, and trim [requirements.txt](requirements.txt), which is a full environment freeze, down to the packages the project actually uses.
- [ ] **Patch-wise agent.** Add the patch-wise agent from the original paper, which this implementation leaves out.

---

## Repository Structure

```
├── train.py              # Training entry point (A3C loop, checkpointing)
├── test.py               # Benchmark evaluation (PSNR + avg reward)
├── demo.py               # Super-resolve a single image, optional action maps
├── model.py              # PixelWiseA3C_InnerState_ConvR: the RL algorithm
├── State.py              # RL environment: applies actions, wraps SR models
├── neuralnet.py          # PixelRL policy/value net, ESPCN, FSRCNN, SRCNN, VDSR, SwinIR
├── swinfir/archs/        # SwinFIR architecture (vendored)
├── utils/
│   ├── common.py         # Colour conversion, blur, resize, PSNR, action-map drawing
│   └── dataset.py        # Patch extraction, .npy caching, batching
├── sr_weight/            # Pretrained weights for the action models (x2/x3/x4)
├── checkpoint/x{2,3,4}/  # Trained PixelRL-SR agents + resumable checkpoints
├── dataset/              # train / validation / test (Set5, Set14, BSD100, Urban100)
├── action_maps/          # Example per-step action maps
├── README/               # Figures used in this README
└── PixelRL-SR.ipynb      # Notebook used to drive training/testing in the cloud
```

---

## Getting Started

### Installation

```bash
git clone <this-repo-url>
cd TSI-Project-master
pip install torch torchvision timm einops basicsr opencv-python numpy matplotlib
# or the full (Linux/CUDA) environment used for training:
# pip install -r requirements.txt
```

A CUDA GPU is strongly recommended. The Transformer actions are very slow on a CPU.

### Train

```bash
python train.py --scale=2 --steps=2000 --batch-size=64 \
                --save-every=50 --save-log=0 --ckpt-dir="checkpoint/x2"
```

- If you run the command again, training **resumes** from `checkpoint/x{scale}/ckpt-x{scale}.pt`. To start from scratch, delete the checkpoint files.
- `--save-log=1` stores the loss, reward and PSNR curves as `.npy` files.
- Delete `dataset/*.npy` when you change scale, so the patches are regenerated.

### Test

```bash
python test.py --scale=2 --ckpt-path="default" --test-set="BSD100"
```

`--test-set` accepts `SET5`, `SET14`, `BSD100` or `URBAN100`. `"default"` loads `checkpoint/x{scale}/PixelRL_SR-x{scale}.pt`.

### Demo

```bash
python demo.py --scale=2 --model-path="default" \
               --draw-action-map=1 --image-path="path/to/low_res.png"
```

This writes `bicubic.png` and `sr.png`. With `--draw-action-map=1`, it also saves one action map per step to `action_maps/`.

---

## What I Learned

- **Reinforcement learning applied to images:** how per-pixel A3C works, why the reward-map convolution is needed, and how a ConvGRU gives a fully convolutional policy some memory.
- **Combining models from different codebases:** most of the work was making the colour space, value range, padding and tensor layout consistent between models. Mistakes there don't raise errors; they only show up as lower PSNR.
- **Working within a compute budget:** running long jobs on a cloud T4, using checkpoints that can be resumed, and seeing how expensive Transformer forward passes are inside an RL loop.
- **Being honest about results:** the headline number improved only slightly. Looking at the action maps and test logs explained why, and those findings were more useful than the PSNR table alone.

---

## References and Credits

- Furuta, Inoue, Yamasaki: **PixelRL: Fully Convolutional Network with Reinforcement Learning for Image Processing**. [arXiv:1912.07190](https://arxiv.org/abs/1912.07190)
- **Multi-Step Reinforcement Learning for Single Image Super-Resolution**. [Papers with Code](https://paperswithcode.com/paper/multi-step-reinforcement-learning-for-single)
- Base implementation: [Nhat-Thanh/PixelRL-SR](https://github.com/Nhat-Thanh/PixelRL-SR) (MIT); ESPCN and FSRCNN weights from the same author
- A3C utilities adapted from [FightingSrain/Pytorch-pixelRL](https://github.com/FightingSrain/Pytorch-pixelRL)
- Liang et al.: **SwinIR: Image Restoration Using Swin Transformer**. [GitHub](https://github.com/JingyunLiang/SwinIR)
- Zhang et al.: **SwinFIR: Revisiting the SwinIR with Fast Fourier Convolution and Improved Training for Image Super-Resolution**. [GitHub](https://github.com/Zdafeng/SwinFIR)
- Benchmarks: [Set5](https://filebox.ece.vt.edu/~jbhuang/project/selfexsr/Set5_SR.zip) · [Set14](https://filebox.ece.vt.edu/~jbhuang/project/selfexsr/Set14_SR.zip) · [BSD100](https://filebox.ece.vt.edu/~jbhuang/project/selfexsr/BSD100_SR.zip) · [Urban100](https://filebox.ece.vt.edu/~jbhuang/project/selfexsr/Urban100_SR.zip)

This project is released under the [MIT License](LICENSE), inherited from the upstream repository.
