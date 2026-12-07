# Anonymous Code Release

Anonymous code for the submission. Hyper-parameters are in `config.yaml`.

## Requirements

- Python >= 3.8
- PyTorch (CUDA recommended)
- `pyyaml`, `numpy`, `scipy`, `tqdm`, `tensorboard`

## Datasets

Place datasets under `./datasets/{Youshu,NetEase,iFashion}/` with:

- `user_bundle_train.txt` / `user_bundle_tune.txt` / `user_bundle_test.txt`
- `user_item.txt`
- `bundle_item.txt`
- `{Dataset}_data_size.txt`

## Pipeline

Training has three stages. Set the dataset (`-d`) and GPU (`-g`) as needed.
Supported datasets: `Youshu`, `NetEase`, `iFashion`. Default model: `CrossCBR`.

### 1. Train the recommender

```bash
python train.py -g 0 -d Youshu -m CrossCBR
```

Add `--resume` to skip training if a checkpoint already exists.

### 2. Train flow-matching generators (UB and UI)

Requires the stage-1 recommender checkpoint.

```bash
python train_gen.py -g 0 -d Youshu -m CrossCBR --target ub
python train_gen.py -g 0 -d Youshu -m CrossCBR --target ui
```

### 3. Distill

Requires stage-1 and stage-2 checkpoints.

```bash
python train_distill.py -g 0 -d Youshu -m CrossCBR
```

## Outputs

- Checkpoints: `./checkpoints/`
- Text logs: `./log/`
- TensorBoard: `./runs/`

Tune hyper-parameters per dataset in `config.yaml` (including `seed`).
