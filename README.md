# UniCSI

[Data](DATA.md) · [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE)

UniCSI learns Wi-Fi channel state information (CSI) representations across datasets with different receiver, antenna and subcarrier configurations. The encoder learns by reconstructing masked inputs. Downstream classifiers use its representations for activity and gesture recognition.

This repository includes the training pipeline, evaluation tools, split utilities and a small CPU example. **Split manifests, CSI recordings, prepared Zarr stores and trained checkpoints are separate inputs.** The CPU example and the release tests work without them.

## Try the model on synthetic data

Use Python 3.10 and run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0
python examples/demo.py
(cd examples && python -m unittest discover -s tests -v)
```

The [example](examples/demo.py) constructs two samples with different numbers of links and valid subcarriers. It prints the masked reconstruction loss and a classification tensor shape of `(2, 4)`. Its compact [reference implementation](examples/unicsi_core/model.py) illustrates the model with random weights. Use the full pipeline below for training and checkpoint evaluation.

## Check the experiment setup

These commands use the Python standard library. They do not start training.

```bash
python -m unittest test.test_release -v
python train.py --help
```

The release tests check preset selection, device partitions and path handling. To validate your own training and validation lists, see [data preparation and layout](DATA.md).

## Pretrain an encoder

Use a CUDA-capable environment for full training. Install the PyTorch 2.6.0 build appropriate for your GPU before installing the remaining [dependencies](requirements.txt). The optional LoRA path also requires `peft`.

```bash
python -m pip install -r requirements.txt
export CSI_DATA_ROOT=/path/to/prepared/stores
export CSI_SPLIT_ROOT=/path/to/split-directories
python train.py --check-data
CUDA_VISIBLE_DEVICES=0 python train.py --preset v2_pretrain_10ds_subcarrier_v2
```

The path check lists all expected stores. It exits with a nonzero status if any Zarr group marker or required split file is missing. For multiple GPUs, launch one process per visible GPU.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc_per_node=2 train.py
```

All four [presets](runner.py) use the ten-source `613_unified_v2` split, 60 epochs and a batch size of 8 per GPU. The first row is the default. An explicit `--preset` takes precedence over the `RUN` environment variable.

| Preset | Input | Device selection |
| --- | --- | --- |
| `v2_pretrain_10ds_subcarrier_v2` | Native frequency grid | All eligible devices |
| `v2_pretrain_device_plus_subcarrier_v2` | Native frequency grid | Source devices only where specified |
| `v2_pretrain_10ds` | Derived three-subcarrier stores | All eligible devices |
| `v2_pretrain_device_plus` | Derived three-subcarrier stores | Source devices only where specified |

The native-grid presets select one subcarrier from each of three frequency strata. Training samples within the strata, while validation and downstream encoding use their midpoints. The [sampler](module/data/subcarrier_sampling.py) shares each selection across all links in a sample. The [tokenizer](module/models/layers/subcarrier_tokenizer.py) embeds the selected frequencies.

## Adapt and evaluate

Keep the run's `config.json` next to its `checkpoint-*` directories. The downstream launcher reads the input format and encoder settings from the run configuration. Set `CSI_FIT_FROM` to the selected **pretraining checkpoint directory**. Omitting it initializes a new encoder.

```bash
export CSI_FIT_FROM=/path/to/pretraining-run/checkpoint-1000
export CSI_DS=widar3_0 CSI_SPLIT=613_unified_v2 CSI_HEAD_VERSION=v1.1

# Train a classifier with the encoder frozen.
CUDA_VISIBLE_DEVICES=0 CSI_FIT_MODE=linear_probing python probe_eval.py

# Alternatively, update the encoder and classifier together.
CUDA_VISIBLE_DEVICES=0 CSI_STAGE=finetune CSI_FIT_MODE=full_finetuning python probe_eval.py
```

Use the selected **downstream checkpoint** for evaluation. This example measures the original input configuration on Widar3.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.eval_probe_checkpoint \
  --checkpoint /path/to/downstream-run/checkpoint-1000 \
  --variants-json '["raw"]' --output outputs/widar3.json
```

### Device+ evaluation

The [partition table](module/data/device_plus_protocol.py) assigns a set of source devices S and a set of new devices N. Train and select the downstream model with S only. Evaluate the same weights on S and on S plus N.

The paired evaluation tools below require the **derived** `v2_pretrain_device_plus` preset. Set `CSI_EXP=hla` explicitly for this preset to match the hierarchical attention used by the downstream launcher. They validate the saved source keys, device assignments and best checkpoint from the completed pretraining run. Preserve the final trainer state when moving the run.

```bash
CUDA_VISIBLE_DEVICES=0 CSI_EXP=hla CSI_LAYER_NUM=4 python train.py --preset v2_pretrain_device_plus

CUDA_VISIBLE_DEVICES=0 python -m scripts.run_device_plus_downstream \
  --dataset widar3_0 --encoder /path/to/device-plus-run/checkpoint-1000 \
  --output-dir outputs/widar3-source
CUDA_VISIBLE_DEVICES=0 python -m scripts.eval_device_plus_checkpoint \
  --dataset widar3_0 --checkpoint outputs/widar3-source/checkpoint-1000 \
  --output outputs/widar3-paired.json
```

Replace all example checkpoint numbers with the steps selected for your runs. The two Device+ commands expect new output paths.

## Code and tests

| Area | Entry point |
| --- | --- |
| Encoder and masked reconstruction | [Model](module/models/csi_pretrain.py) · [Configuration](config/model/csi_pretrain_config.py) |
| Training and checkpoint loading | [Pipeline](module/pipeline.py) · [Trainer](module/training/trainer.py) |
| Raw and derived inputs | [Raw loaders](module/data/zarr_dataset.py) · [Additional sources](module/data/heldout_zarr_dataset.py) · [Derived loader](module/data/derived_zarr_dataset.py) |
| Task definitions and transfer | [Task registry](module/data/classification_tasks.py) · [Downstream launcher](probe_eval.py) |

With the full environment installed, run `python -m unittest discover -s test -v`. The real-data integration checks require the corresponding prepared stores and `CSI_TEST_REAL_DATA=1`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for bug reports, protocol changes, tests and pull requests. Maintainers preparing a first release can follow the [GitHub upload guide (中文)](docs/GITHUB_UPLOAD.md).

## License

UniCSI code is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for the Chronos-2 and Transformers attributions. Third-party datasets and dependencies retain their own licenses. Obtain each dataset under its original terms before preparing the inputs described in [DATA.md](DATA.md).
