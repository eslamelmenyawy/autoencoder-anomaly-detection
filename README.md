<div align="center">

# Autoencoder Anomaly Detection for Visual Inspection

**Unsupervised defect detection and localisation, from training to a production REST API.**

Train on *good* parts only. Detect and localise defects the model has never seen.<br/>Benchmarked on the real **MVTec AD bottle** dataset: image AUROC up to **0.995**.

[![CI](https://github.com/eslamelmenyawy/autoencoder-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/eslamelmenyawy/autoencoder-anomaly-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![ONNX](https://img.shields.io/badge/ONNX%20Runtime-export-005CED)
![OpenVINO](https://img.shields.io/badge/OpenVINO-ready-0071C5)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

<img src="docs/images/nexteye_viewer_demo.gif" width="720" alt="Live inspection viewer: OK/DEFECT verdict, defect outline and heatmap on MVTec AD bottle"/>

<sub>VAE on the MVTec AD bottle test set in the live inspection viewer (<code>tools/viewer.py</code>): verdict, defect outline, heatmap and running counts</sub>

</div>

---

## Why this project

On a production line, defects are rare and every one looks different, so collecting and labelling enough defect images for a supervised detector is slow and expensive. Normal parts, on the other hand, are plentiful.

An **autoencoder trained only on normal images** learns to reconstruct what "good" looks like. When it sees a defect, it cannot reconstruct it, and the **reconstruction error becomes a pixel-level anomaly map**. No defect labels are needed for training.

This repository is a complete, production-style implementation of that idea:

- **Three architectures** behind one interface: Convolutional AE, Variational AE and Memory-augmented AE (MemAE)
- **SSIM + L2 anomaly maps** with Gaussian smoothing and top-k image scoring
- **Threshold calibration on held-out normal images only** (no test-set leakage)
- **Full evaluation**: image AUROC, pixel AUROC, AP, per-defect AUROC, F1, latency, plus report figures
- **Single-graph ONNX export** (model **and** scoring head), verified numerically against PyTorch, with optional OpenVINO IR
- **Deployment without PyTorch**: ONNX Runtime predictor, FastAPI service and a slim Docker image
- **Engineering**: typed YAML configs, CLI, 18 tests (unit + end-to-end), CI on Python 3.10–3.12, Ruff

---

## Results: MVTec AD — bottle

All three models trained with this code on the real [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) **bottle** category: 209 good training images (10% held out for validation and threshold calibration), 83 test images (20 good, 63 defective across 3 defect types), 128×128 input, 200 epochs, NVIDIA RTX 4060.

| Model | Params | Image AUROC | Pixel AUROC | F1 @ calibrated threshold | Missed defects (of 63) | False alarms (of 20 good) |
|---|---|---|---|---|---|---|
| ConvAE | 6.6M | 0.993 | **0.969** | **0.960** | **3** | 2 |
| VAE | 2.4M | **0.995** | 0.964 | 0.959 | 5 | **0** |
| MemAE | 2.5M | 0.988 | 0.958 | 0.950 | 6 | **0** |

<sub>Image AUROC: image-level detection. Pixel AUROC: defect localisation against the ground-truth masks. F1, missed defects and false alarms use the threshold calibrated on held-out **good** images only (99th percentile), so they reflect real deployment behaviour.</sub>

**Per-defect image AUROC**

| Model | broken_large | broken_small | contamination |
|---|---|---|---|
| ConvAE | 1.000 | 1.000 | 0.979 |
| VAE | 1.000 | 1.000 | **0.986** |
| MemAE | 1.000 | 1.000 | 0.964 |

**Example predictions** (input · reconstruction · anomaly heatmap · ground-truth mask)

<p align="center">
  <img src="docs/images/mvtec_bottle_examples.png" width="720" alt="Input, reconstruction, anomaly heatmap and ground truth for each defect type"/>
</p>

**Score distribution and ROC per defect type**

<p align="center">
  <img src="docs/images/mvtec_bottle_scores_roc_vae.png" width="820" alt="VAE score distribution and per-defect ROC curves"/>
  <img src="docs/images/mvtec_bottle_scores_roc_conv_ae.png" width="820" alt="ConvAE score distribution and per-defect ROC curves"/>
  <img src="docs/images/mvtec_bottle_scores_roc_memae.png" width="820" alt="MemAE score distribution and per-defect ROC curves"/>
</p>

### Observations

- **Every broken bottle is detected by all three models** (AUROC 1.000 on broken_large and broken_small), and the heatmaps land on the damaged region, as the pixel AUROC of 0.96–0.97 confirms.
- **Contamination is the hard case.** All missed defects are contamination: small, low-contrast particles that change only a few pixels of the reconstruction, so their scores sit just above the good bottles (score range ≈ 0.10–0.12 in the histograms).
- **VAE is the best all-round model for deployment:** highest image AUROC (0.995), zero false alarms on good bottles, and the smallest network (2.4M parameters).
- **ConvAE misses the fewest defects (3) and localises best** (pixel AUROC 0.969), at the cost of 2 false alarms and ~2.7× more parameters, because of its large fully-connected bottleneck.
- **MemAE is the most conservative:** zero false alarms but the most missed contamination defects (6). Small contamination is close enough to normal texture that its memory of normal patterns can still reconstruct it, which hides the defect.
- **The threshold is a tunable trade-off.** For the VAE, the highest-scoring good bottle scores 0.108 and the calibrated threshold is 0.117. Lowering the threshold to 0.109 catches one more contamination defect (4 missed instead of 5) while keeping zero false alarms. `tools/viewer.py` shows this live with a slider.
- All three models are within 0.007 image AUROC of each other, so on this category the choice depends on the cost of a missed defect versus a false alarm, not on raw accuracy.

> **Limits of this benchmark.** The bottle test set has only 20 good images, so one false alarm moves the false-positive rate by 5%, and each number comes from a single training run (seed 42). Differences below about 0.01 AUROC between the models should be read as a tie. The 0.109 threshold above was read off the test scores to show the trade-off; in deployment the threshold is calibrated on good images only. Bottle is also one of the easier MVTec AD categories; results on harder categories are listed under future work.

**Reproduce:** the exact settings are in `configs/mvtec_bottle_{conv_ae,vae,memae}.yaml`.

```bash
aead train --config configs/mvtec_bottle_vae.yaml --evaluate
```

### Inspection viewer

`tools/viewer.py` plays the test set like a production line: each image is shown with its OK/DEFECT verdict, the defect heatmap and outline only when a defect is flagged, the ground truth, and live counts of caught / missed / false alarms. The threshold can be changed live with a slider or the W/S keys, and the playback can be shuffled and saved as an MP4.

```bash
pip uninstall -y opencv-python-headless && pip install opencv-python   # the window needs the GUI build
python tools/viewer.py --model runs/bottle_vae_200/best.pt --data data/mvtec/bottle/test --shuffle
python tools/viewer.py --model runs/bottle_vae_200/best.pt --data data/mvtec/bottle/test \
    --shuffle --seed 42 --threshold 0.109 --no-show --save demo.mp4
```

---

## How it works

```mermaid
flowchart LR
    A[Normal images only] -->|train| B[Autoencoder<br/>ConvAE · VAE · MemAE]
    B --> C[Reconstruction]
    D[Test image] --> B
    D --> E[Scoring head]
    C --> E
    E -->|L2 + SSIM residual<br/>Gaussian smoothing| F[Anomaly map]
    F -->|mean of top-k% pixels| G[Image score]
    G -->|threshold calibrated on<br/>held-out normal images| H{OK / ANOMALY}
```

| Model | Idea | Why it helps |
|---|---|---|
| **ConvAE** | Conv encoder → dense 128-d bottleneck → conv decoder | A tight global bottleneck can only encode "normal" structure |
| **VAE** | Gaussian posterior at every position of a 16 × 8 × 8 latent grid, KL-regularised (β = 0.01); posterior mean at inference | Compact, smooth latent; deterministic scores at test time |
| **MemAE** ([Gong et al., ICCV 2019](https://arxiv.org/abs/1904.02639)) | Every latent position is rebuilt from a sparse, cosine-addressed mix of 100 learned *normal* memory slots | Stops the AE from "generalising too well" and reconstructing defects |

**Training details that matter**

- **SSIM warm-up.** Training starts with pure MSE and linearly ramps in SSIM over the first 10 epochs. SSIM has weak gradients when the output is still a blurry mean image, so starting with MSE avoids that local minimum.
- **Float32 loss under mixed precision.** The forward pass runs in float16 (AMP), but the SSIM + L2 loss is computed in float32 outside autocast; SSIM in float16 is numerically unstable and can produce negative losses.
- **Stable MemAE and VAE.** MemAE uses cosine addressing at every spatial position, as in the original paper, so it cannot collapse onto a single memory slot. The VAE uses a spatial posterior initialised near-deterministic (σ ≈ 0.05) with β = 0.01, which avoids posterior collapse.
- **Checkpoint selection** uses validation loss on held-out normal images; early stopping is disabled during warm-up.
- **The scoring head is an `nn.Module`**, so the anomaly map, smoothing and top-k score are exported inside the ONNX graph. Deployment code never re-implements scoring, so there's no train/serve skew.

---

## Quick start

```bash
git clone https://github.com/eslamelmenyawy/autoencoder-anomaly-detection.git
cd autoencoder-anomaly-detection

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or /cpu
pip install -e ".[train,serve,dev]"
```

Download the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) **bottle** category and extract it to `data/mvtec/bottle`, then:

```bash
aead train --config configs/mvtec_bottle_vae.yaml --evaluate         # 1. train + evaluate
aead export --checkpoint runs/bottle_vae_200/best.pt                   # 2. ONNX (+ --format openvino)
aead predict --model runs/bottle_vae_200/export/model.onnx \
             --source data/mvtec/bottle/test/contamination --out predictions  # 3. batch inference + heatmaps
aead serve --model runs/bottle_vae_200/export/model.onnx                # 4. REST API on :8000
```

Use `configs/mvtec_bottle_conv_ae.yaml` or `configs/mvtec_bottle_memae.yaml` to train the other two models. No dataset at hand? `aead synth --out data/synthetic` generates a small synthetic inspection dataset in seconds for a quick pipeline check.

### REST API

```bash
curl -F "file=@data/mvtec/bottle/test/broken_large/000.png" "http://localhost:8000/predict?heatmap=true"
```

Response format (values depend on the image and model):

```json
{
  "filename": "000.png",
  "score": 0.2064,
  "threshold": 0.1172,
  "is_anomaly": true,
  "label": "ANOMALY",
  "latency_ms": 20.91,
  "heatmap_png_base64": "iVBORw0KGgo..."
}
```

Interactive docs are at `http://localhost:8000/docs`. `GET /health` and `GET /model` are available for orchestration.

### Docker (inference only, no PyTorch)

```bash
aead export --checkpoint runs/bottle_vae_200/best.pt
docker build -t aead-api --build-arg MODEL_DIR=runs/bottle_vae_200/export .
docker run -p 8000:8000 aead-api
```

---

## Using your own data

Any dataset in the **MVTec AD layout** works without code changes:

```
your_dataset/
├── train/good/             ← normal images only (training)
├── test/good/              ← normal test images
├── test/<defect_type>/     ← defective test images
└── ground_truth/<defect_type>/<image>_mask.png   ← optional, enables pixel AUROC
```

```bash
aead train --config configs/vae.yaml --data path/to/your_dataset --name my_product --evaluate
```

8-bit and 16-bit images (common with industrial cameras) are both supported. See the full guide, with a tuning table for real data, in [docs/CUSTOM_DATASET.md](docs/CUSTOM_DATASET.md). Adjust `image_size`, `channels` and `latent_dim` in the YAML for larger inputs.

---

## Configuration

Every run is driven by a YAML file (see [`configs/`](configs)); unknown keys raise an error, so typos never fail silently.

| Section | Key | Default | Meaning |
|---|---|---|---|
| `model` | `name` | `conv_ae` | `conv_ae`, `vae` or `memae` |
| `model` | `latent_dim` | `128` | ConvAE bottleneck size / MemAE memory-item size (smaller = stronger anomaly signal, blurrier reconstructions) |
| `model` | `kl_weight` | `0.01` | VAE β (larger values cause posterior collapse) |
| `model` | `memory_size` | `100` | MemAE memory slots |
| `train` | `ssim_weight` / `ssim_warmup_epochs` | `0.5` / `10` | SSIM share of the loss and its warm-up |
| `scoring` | `ssim_weight` | `0.5` | 0 = pure L2 residual, 1 = pure SSIM residual |
| `scoring` | `blur_sigma` | `4.0` | Gaussian smoothing of the anomaly map |
| `scoring` | `topk_ratio` | `0.01` | Image score = mean of the top 1% anomaly-map pixels |
| `scoring` | `threshold_percentile` | `99.0` | Decision threshold percentile on held-out normal scores |

---

## Project structure

```
autoencoder-anomaly-detection/
├── src/aead/
│   ├── models/          # ConvAE, VAE, MemAE (+ shared encoder/decoder)
│   ├── scoring.py       # SSIM, anomaly maps, top-k scoring (ONNX-exportable)
│   ├── engine.py        # training loop, SSIM warm-up, calibration, checkpoints
│   ├── evaluate.py      # metrics, latency and report figures
│   ├── metrics.py       # image/pixel AUROC, AP, F1, per-defect AUROC
│   ├── export.py        # ONNX (+ OpenVINO) export with numerical verification
│   ├── inference.py     # unified predictor: .pt / .onnx / .xml (no torch for ONNX)
│   ├── api.py           # FastAPI service
│   ├── synthetic.py     # synthetic inspection dataset with pixel masks
│   ├── data.py · datasets.py · config.py · visualize.py · cli.py
├── configs/             # conv_ae · vae · memae, plus mvtec_bottle_* (README results)
├── tools/viewer.py      # live inspection viewer: heatmaps, threshold slider, MP4 export
├── tests/               # unit + end-to-end tests (train → export → API)
├── docs/images/         # figures used in this README
├── Dockerfile · Makefile · pyproject.toml
└── .github/workflows/ci.yml
```

---

## Testing

```bash
pytest          # 18 tests, ~40 s on CPU
ruff check src tests tools
```

The end-to-end tests train a tiny model, evaluate it, export to ONNX, check that ONNX matches PyTorch, check that the ONNX path never imports PyTorch, and call the REST API.

---

## Future work

- **Harder MVTec AD categories** (metal_nut, screw, carpet, tile) at 256×256 input, where small and textured defects separate the three architectures more clearly
- **Better contamination detection:** higher input resolution and a smaller top-k ratio so small, low-contrast defects contribute more to the image score
- **Feature-reconstruction variant** on a pretrained backbone (closer to PatchCore-level accuracy)
- **NVIDIA Jetson deployment:** ONNX → TensorRT FP16/INT8 engine with on-device latency benchmarks
- **INT8 quantisation** with OpenVINO NNCF and a latency comparison
- **Industrial camera input** (Basler / GenICam) for live line inspection

## References

- Gong et al., *Memorizing Normality to Detect Anomaly: Memory-augmented Deep Autoencoder*, ICCV 2019 — [arXiv:1904.02639](https://arxiv.org/abs/1904.02639)
- Bergmann et al., *Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders*, VISAPP 2019 — [arXiv:1807.02011](https://arxiv.org/abs/1807.02011)
- Kingma & Welling, *Auto-Encoding Variational Bayes*, ICLR 2014 — [arXiv:1312.6114](https://arxiv.org/abs/1312.6114)
- Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019

---

<div align="center">

Built by **Sam (Islam) Elmenyawy** · AI/ML Engineer, Computer Vision & Industrial Inspection<br/>
[LinkedIn](https://www.linkedin.com/in/islam-ahmed-00188015a/) · [GitHub](https://github.com/eslamelmenyawy)

</div>
