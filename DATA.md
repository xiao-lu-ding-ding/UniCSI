# Preparing data for UniCSI

Keep split lists and dataset metadata local. The repository provides loaders and validation scripts. Obtain the original datasets under their respective terms and prepare the corresponding **Zarr v2 groups** before running the training pipeline. Dataset-specific conversion from the original downloads is outside this release.

## Locations

Set these variables before starting Python. Defaults are relative to the repository root.

| Variable | Default | Contents |
| --- | --- | --- |
| `CSI_DATA_ROOT` | `data/` | Zarr groups |
| `CSI_SPLIT_ROOT` | `data_separation_files/` | Parent directory of the split versions |
| `CSI_OUTPUT_ROOT` | `train_record/` | New runs, checkpoints and logs unless an explicit output path is provided |

The two input formats use the following paths under `CSI_DATA_ROOT`. Prepare the column matching your preset.

| Source | Native grid | Derived |
| --- | --- | --- |
| `widar3_0` | `widar3/type1_int8` | `widar3/amp_f16_sub3_ts200_v1` |
| `xrf55_0` | `xrf55/xrf55_int8` | `xrf55/amp_f16_sub3_idx2_v1` |
| `wicv_0` | `wicv/wicv_int8` | `wicv/amp_f16_sub3_ts200_v1` |
| `exposing_0` | `exposing/exposing_csi_int32` | `exposing/amp_f16_sub3band4_v1` |
| `wigitation_0` | `wigitation/wigitation_amp_f16` | `wigitation/amp_f16_sub3_v1` |
| `wimans_0` | `wimans/wimans_int8` | `wimans/amp_f16_sub3_v1` |
| `wifitad_0` | `wifitad/wifitad_h2_u16` | `wifitad/amp_f16_sub3_v1` |
| `ntufi_har_0` | `ntu-fi/ntufi_har_h2_u32` | `ntu-fi/amp_f16_sub3_v1` |
| `mmfi_0` | `mmfi/mmfi_int16` | `mmfi/amp_f16_sub3_v1` |
| `war_0` | `war/war_f32` | `war/amp_f16_sub3_v1` |

For a raw store outside the common root, map the source key to an absolute path.

```bash
export CSI_ZARR_PATH_OVERRIDES_JSON='{"widar3_0":"/path/to/widar3/type1_int8"}'
python train.py --check-data
```

This override affects only raw stores. Derived paths still use `CSI_DATA_ROOT`. See [locations.py](module/data/locations.py) for the complete set of sources and preprocessing parameters. To check the derived paths, use `python train.py --check-data --preset v2_pretrain_10ds`.

## Matching a store to the split

1. Identify the source key and look up its stored array names, shapes, data types and metadata in your local `613_unified_v2/0_training_info.json`.
2. Match each split identifier to the recording or segment used by its loader. Raw groups typically provide an `offset` array, a sample index such as `name_to_idx`, and a source-specific signal array such as `csi`, `csi_amp` or `csi_h2`. Timestamp-based sampling requires timestamps. Check the relevant [base loader](module/data/zarr_dataset.py) or [source-specific loader](module/data/heldout_zarr_dataset.py) before converting a dataset.
3. Preserve the device ordering used by the [Device+ partition](module/data/device_plus_protocol.py). Matching tensor sizes alone cannot verify device identity.
4. For derived stores, consult the [derived loader](module/data/derived_zarr_dataset.py). The optional `python -m scripts.check_device_plus_pretrain_spec --live` check reads actual derived stores and also requires the OctoNet and XRFv2 evaluation views.

## Local split files

Set `CSI_SPLIT_ROOT` to the parent of your versioned split directories. Each version needs `0_training_info.json` and the applicable `train_<source>.txt`, `val_<source>.txt` and `test_<source>.txt` files. Each line identifies one sample as indexed by the local store. Separate views may require additional lists. Keep all views of a recording in the same partition.

If you have the complete v1 lists, [the migration script](scripts/build_pretrain10_unified_split.py) derives the v2 recording lists from the WAR segments. The destination must be new.

```bash
export CSI_SPLIT_ROOT=/path/to/split-directories
python -m scripts.build_pretrain10_unified_split --input-split "$CSI_SPLIT_ROOT/613_unified_v1" --output-split "$CSI_SPLIT_ROOT/613_unified_v2"
```

With v2 available, validate its source and device membership before training.

```bash
python -m scripts.check_device_plus_pretrain_spec
python -m scripts.check_encoder_ablation_pretrain_spec
```

## Split versions

- `613_unified_v2` includes recording-level WAR membership for pretraining and segment-level membership for classification. It is the split used by the four pretraining presets.
- `613_unified_v1` preserves the older downstream default in `probe_eval.py`. Select `CSI_SPLIT=613_unified_v2` explicitly for the workflow in the [README](README.md).

The [classification registry](module/data/classification_tasks.py) distinguishes logical tasks from storage keys. For example, `CSI_DS=signfi276` combines the two SignFi directions under one label space.
