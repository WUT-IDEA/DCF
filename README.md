# DCF: Disentangle-then-Calibrate Framework

This repository contains the official implementation of our AAAI 2027 paper:

**What Does Composition Bring to Popularity Debiasing in Bundle Recommendation? Two Sides of a Coin**

Ming Li, Lin Li, Zhengkai Tu, Jingling Yuan, and Jimmy Xiangji Huang.

The 41st AAAI Conference on Artificial Intelligence (AAAI-27), 2027.

## Citation

If you find our work or code useful in your research, please cite our paper:

```bibtex
@inproceedings{DCF:aaai27,
  author    = "Li, Ming and Li, Lin and Tu, Zhengkai and Yuan, Jingling and Huang, Jimmy Xiangji",
  year      = 2027,
  title     = "{What Does Composition Bring to Popularity Debiasing in Bundle Recommendation? Two Sides of a Coin}",
  booktitle = "Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)",
}
```

## Requirements

- Python >= 3.8
- PyTorch (CUDA recommended)
- PyYAML
- NumPy
- SciPy
- tqdm
- TensorBoard

## Datasets

We conduct experiments on three widely used bundle recommendation datasets: **Youshu, NetEase, and iFashion**.

Place the datasets under `./datasets/` with the following structure:

```text
datasets/
├── Youshu/
├── NetEase/
└── iFashion/
```

Each dataset directory should contain the following files:

```text
user_bundle_train.txt
user_bundle_tune.txt
user_bundle_test.txt
user_item.txt
bundle_item.txt
{Dataset}_data_size.txt
```

## Training Pipeline

The training pipeline consists of three stages. Specify the dataset (`-d`), GPU (`-g`), and backbone model (`-m`) as needed.

Supported datasets: `Youshu`, `NetEase`, and `iFashion`.

### Stage 1: Train the Backbone Recommender

```bash
python train.py -g 0 -d Youshu -m CrossCBR
```

Use `--resume` to skip training if a pre-trained checkpoint is available.

### Stage 2: Train the Flow-Matching Generators

This stage requires the pre-trained recommender checkpoint from Stage 1.

```bash
python train_gen.py -g 0 -d Youshu -m CrossCBR --target ub
python train_gen.py -g 0 -d Youshu -m CrossCBR --target ui
```

### Stage 3: Distillation

This stage requires the checkpoints from Stages 1 and 2.

```bash
python train_distill.py -g 0 -d Youshu -m CrossCBR
```

## Hyperparameters

Dataset-specific hyperparameters and random seeds are provided in `config.yaml`.

## Outputs

Training outputs are saved in the following directories:

- Checkpoints: `./checkpoints/`
- Training logs: `./log/`
- TensorBoard logs: `./runs/`

## Contact

For any questions regarding the paper or implementation, please open an issue or contact Ming Li (liming7677@whut.edu.cn).
