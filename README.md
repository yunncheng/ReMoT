<h1 align="center">ReMoT</h1>

<p align="center"><strong>Reading, Not Adapting: Unlocking Frozen Visual Knowledge for AI-Generated Image Detection</strong></p>

<p align="center">
  <a href="https://yunncheng.github.io/ReMoT/"><img src="assets/project-page.svg" alt="ReMoT project page"></a>
  <a href="https://arxiv.org/abs/2611.34719"><img src="https://img.shields.io/badge/arXiv-2611.34719-B31B1B.svg?logo=arxiv" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/Yunncheng/ReMoT"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Hugging%20Face-FFD21E" alt="Weights on Hugging Face"></a>
</p>

ReMoT detects AI-generated images using aligned RGB and wavelet views and a frozen DINOv3 ViT-L/16. Staged attention lets the views exchange evidence, while fusion queries read both streams across layers. The released model uses **3,074 trainable parameters**.

<p align="center">
  <img src="assets/framework.png" alt="ReMoT framework showing aligned RGB and DWT views, staged joint attention, and progressive fusion-query readout">
</p>

## 📢 News

- **2026-11-25** · The paper, source code, and model weights are available.

## 📦 Model weights

| Checkpoint | Backbone | Training data | Filename | Download |
| --- | --- | --- | --- | --- |
| ReMoT | DINOv3 ViT-L/16 | GenImage SD v1.4 | `remot-vitl16.pth` | [Hugging Face](https://huggingface.co/Yunncheng/ReMoT) |

The checkpoint includes the DINOv3 weights needed for evaluation. [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)

## 🛠️ Installation

Run the commands from the directory containing this README.

```bash
conda env create -f environment.yml
conda activate remot
```

## ⚡ Quick start

### Evaluate

Set `eval.path` and `eval.folder_names` to your dataset root and class folders in real, fake order. For a fake-only dataset, use `null` for the real folder. Leave `eval.subsets` empty for automatic discovery, or list the relative paths of the subsets to evaluate. [Data config](configs/data.yaml)

```bash
hf download Yunncheng/ReMoT remot-vitl16.pth --local-dir checkpoints
bash scripts/eval.sh --resume checkpoints/remot-vitl16.pth
```

For the paper's GenImage and AIGCDetectBench protocol, encode synthetic images once at JPEG quality 96 and keep the original real images.

### Train

Set `model.dinov3_path` to your local DINOv3 ViT-L/16 directory. For the paper recipe, set `train.path` to the GenImage SD v1.4 training split and `train.folder_names` to `[nature, ai]`. [ReMoT config](configs/remot.yaml) · [Data config](configs/data.yaml)

```bash
bash scripts/train.sh
```

To enable validation, uncomment `val` and set its path in the data config. Both launchers default to one GPU. For two-GPU training with the paper's effective batch size, use `GPU_NUM=2 bash scripts/train.sh --batch_size 48`.

## ⚙️ Configuration

Use `--set section.field=value` to override YAML fields from the command line. Use the `data.` prefix for dataset settings. [ReMoT config](configs/remot.yaml) · [Data config](configs/data.yaml)

## 📜 License

The ReMoT source code is licensed under Apache 2.0. [License text](LICENSE)

## 📄 Citation

```bibtex
@misc{guo2026remot,
  title         = {Reading, Not Adapting: Unlocking Frozen Visual Knowledge for {AI}-Generated Image Detection},
  author        = {Guo, Yuncheng and Dong, Ying and Gu, Xiaodong},
  year          = {2026},
  eprint        = {2611.34719},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.34719}
}
```
