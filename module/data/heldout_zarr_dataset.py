"""Raw-zarr adapters for transfer and held-out classification datasets.

Each adapter owns source-specific interpretation only: native CSI arrays,
sampling, label extraction, domain-faithful sample names, and (where needed)
recording/segment views.  Logical task composition and train/val/test membership
live in ``classification_tasks.py`` and the frozen split files.
"""

from __future__ import annotations

import numpy as np
import torch

from core.registries import DATASET
from module.data.zarr_dataset import ZarrDataset
from module.datasets_info import get_zarr_data_path


def _even_indices(total: int, count: int | None) -> list[int] | None:
    if count is None:
        return None
    if not 0 < int(count) <= total:
        raise ValueError(f"subcarrier_num must be in [1,{total}], got {count}")
    return np.linspace(0, total - 1, int(count), dtype=np.int64).tolist()


@DATASET.register_module("ntufi_har_0")
class ZarrDatasetNtuFiHar(ZarrDataset):
    """NTU-Fi HAR: one TX, three RX, 114 subcarriers, 500 Hz, six classes.

    The raw store contains integer ``|H|^2`` because the released amplitude was
    proven to be ``10*log10(|H|^2)``.  ``amp_scale='db'`` reproduces the release;
    ``linear`` returns ``|H|``.  The source has no phase.
    """

    csi_array_name = "csi_h2"
    raw_has_tx_axis = False
    SRC_HZ = 500
    TARGET_HZ = 200
    N_SUB = 114

    def __init__(
        self,
        data_list=None,
        label_offset=-1,
        subcarrier_num=None,
        amp_scale="db",
        **kwargs,
    ):
        super().__init__(
            zarr_path=get_zarr_data_path("ntufi_har_0"),
            data_list=data_list,
            time_downsample_mode="ntufi_fractional",
            label_offset=label_offset,
            **kwargs,
        )
        if amp_scale not in {"db", "linear"}:
            raise ValueError(f"amp_scale must be 'db' or 'linear', got {amp_scale!r}")
        self.amp_scale = amp_scale
        self.chosen_subcarriers = _even_indices(self.N_SUB, subcarrier_num)
        self._an_ant = np.asarray(self.root["anomaly_ant"][:], dtype=np.int64)
        self._an_sub = np.asarray(self.root["anomaly_sub"][:], dtype=np.int64)
        self._an_time = np.asarray(self.root["anomaly_time"][:], dtype=np.int64)
        self._an_db = np.asarray(self.root["anomaly_db"][:])

    def _downsampled_offsets(self, length: int) -> np.ndarray:
        step = self.SRC_HZ / self.TARGET_HZ
        indices = np.unique(np.round(np.arange(0, length, step)).astype(np.int64))
        return indices[indices < length]

    def _get_time_indices(self, start, end):
        return int(start) + self._downsampled_offsets(int(end) - int(start))

    @staticmethod
    def _db_from_h2(h2):
        return 10.0 * np.log10(np.maximum(h2, 1.0))

    def _patch_anomalies(self, values, start, end, time_sel, subcarriers, convert):
        lo = int(np.searchsorted(self._an_time, start))
        hi = int(np.searchsorted(self._an_time, end))
        selected = None if subcarriers is None else np.asarray(subcarriers)
        for row in range(lo, hi):
            global_time = int(self._an_time[row])
            time_pos = int(np.searchsorted(time_sel, global_time))
            if time_pos >= len(time_sel) or time_sel[time_pos] != global_time:
                continue
            subcarrier = int(self._an_sub[row])
            if selected is None:
                sub_pos = subcarrier
            else:
                positions = np.nonzero(selected == subcarrier)[0]
                if not len(positions):
                    continue
                sub_pos = int(positions[0])
            values[int(self._an_ant[row]), sub_pos, time_pos] = convert(self._an_db[row])
        return values

    def _load_device_sample(
        self,
        local_idx,
        chosen_antennas=None,
        chosen_subcarriers=None,
        output_time_range=None,
    ):
        start = int(np.asarray(self.offset[local_idx]))
        end = int(np.asarray(self.offset[local_idx + 1]))
        if end <= start:
            return None
        subcarriers = chosen_subcarriers or self.chosen_subcarriers
        time_sel = self._get_time_indices(start, end)
        if output_time_range is not None:
            output_start, output_end = (int(value) for value in output_time_range)
            if (
                output_start < 0
                or output_end <= output_start
                or output_end > len(time_sel)
            ):
                raise ValueError(
                    f"invalid output window {output_time_range} "
                    f"for downsampled length {len(time_sel)}"
                )
            time_sel = time_sel[output_start:output_end]
        h2 = np.asarray(
            self.csi.oindex[:, self._selector(subcarriers), time_sel],
            dtype=np.float64,
        )
        if self.amp_scale == "db":
            values = self._db_from_h2(h2)
            convert = lambda value: value
        else:
            values = np.sqrt(h2)
            convert = lambda value: np.power(10.0, np.float64(value) / 20.0)
        values = self._patch_anomalies(
            values,
            start,
            end,
            time_sel,
            subcarriers,
            convert,
        ).astype(np.float32)
        csi = torch.from_numpy(values).unsqueeze(0).unsqueeze(0)
        timestamp = torch.arange(csi.shape[-1], dtype=torch.float32) * (
            1e6 / self.TARGET_HZ
        )
        return {"csi": csi, "timestamp": timestamp, "local_idx": local_idx}

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(
            sample_name,
            chosen_devices=chosen_devices,
            chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers,
        )


@DATASET.register_module("csida_0")
class ZarrDatasetCsida(ZarrDataset):
    """CSIDA/CSI-301: complex Atheros CSI, 3 RX × 114 subcarriers, 1000 Hz."""

    raw_has_tx_axis = False
    N_SUB = 114
    SRC_HZ = 1000
    TARGET_HZ = 200

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, **kwargs):
        super().__init__(
            zarr_path=get_zarr_data_path("csida_0"),
            data_list=data_list,
            time_downsample_mode="index",
            time_stride=self.SRC_HZ // self.TARGET_HZ,
            label_offset=label_offset,
            **kwargs,
        )
        self.chosen_subcarriers = _even_indices(self.N_SUB, subcarrier_num)

    def _load_timestamp(self, time_sel):
        count = (
            len(range(*time_sel.indices(self.csi.shape[-1])))
            if isinstance(time_sel, slice)
            else len(time_sel)
        )
        return torch.arange(count, dtype=torch.float32) * (1e6 / self.TARGET_HZ)

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(
            sample_name,
            chosen_devices=chosen_devices,
            chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers,
        )


@DATASET.register_module("war_0")
class ZarrDatasetWar(ZarrDataset):
    """WAR with explicit ``recording`` and ``segment`` sample units.

    Each recording contains one annotated activity segment and mostly idle
    frames.  The raw store keeps both; SSL defaults to the recording view while
    classification must request ``unit='segment'``.  Segment names are
    ``<recording>#seg0`` so recording-level split membership can be inherited
    without leakage.
    """

    csi_array_name = "csi_amp"
    raw_has_tx_axis = False
    N_SUB = 30
    SRC_HZ = 1000
    TARGET_HZ = 200

    def __init__(
        self,
        data_list=None,
        label_offset=-1,
        subcarrier_num=None,
        unit="recording",
        **kwargs,
    ):
        if unit not in {"recording", "segment"}:
            raise ValueError(f"WAR unit must be 'recording' or 'segment', got {unit!r}")
        super().__init__(
            zarr_path=get_zarr_data_path("war_0"),
            data_list=data_list,
            time_downsample_mode="index",
            time_stride=self.SRC_HZ // self.TARGET_HZ,
            label_offset=label_offset,
            **kwargs,
        )
        self.unit = unit
        self.csi_amp = self.root["csi_amp"]
        self.csi_pha = self.root["csi_pha"]
        self.segment_start = np.asarray(self.root["segment_start"][:], dtype=np.int64)
        self.segment_end = np.asarray(self.root["segment_end"][:], dtype=np.int64)
        self.chosen_subcarriers = _even_indices(self.N_SUB, subcarrier_num)
        self.recording_name_to_idx = {
            str(name): int(index) for name, index in dict(self.name_to_idx).items()
        }
        if unit == "segment":
            self.name_to_idx = {
                f"{name}#seg0": index
                for name, index in self.recording_name_to_idx.items()
            }

    def _absolute_bounds(self, local_idx: int) -> tuple[int, int]:
        recording_start = int(np.asarray(self.offset[local_idx]))
        recording_end = int(np.asarray(self.offset[local_idx + 1]))
        if self.unit == "recording":
            return recording_start, recording_end
        return (
            recording_start + int(self.segment_start[local_idx]),
            recording_start + int(self.segment_end[local_idx]),
        )

    def get_sample_length(self, sample_name, chosen_devices=None):
        local_idx = int(self.name_to_idx[sample_name])
        start, end = self._absolute_bounds(local_idx)
        return (end - start + self.time_stride - 1) // self.time_stride

    def _load_device_sample(
        self,
        local_idx,
        chosen_antennas=None,
        chosen_subcarriers=None,
        output_time_range=None,
    ):
        start, end = self._absolute_bounds(int(local_idx))
        if end <= start:
            return None
        time_sel = self._output_time_selection(
            start, end, output_time_range=output_time_range
        )
        sub_sel = self._selector(chosen_subcarriers or self.chosen_subcarriers)
        ant_sel = self._selector(chosen_antennas)
        amp_db = np.asarray(
            self.csi_amp.oindex[ant_sel, sub_sel, time_sel],
            dtype=np.float32,
        )
        phase = np.asarray(
            self.csi_pha.oindex[ant_sel, sub_sel, time_sel],
            dtype=np.float32,
        )
        magnitude = np.power(10.0, amp_db / 20.0)
        csi = torch.from_numpy(
            np.stack(
                [magnitude * np.cos(phase), magnitude * np.sin(phase)],
                axis=0,
            )
        ).unsqueeze(1)
        timestamp = torch.arange(csi.shape[-1], dtype=torch.float32) * (
            1e6 / self.TARGET_HZ
        )
        return {"csi": csi, "timestamp": timestamp, "local_idx": int(local_idx)}

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(
            sample_name,
            chosen_devices=chosen_devices,
            chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers,
        )


@DATASET.register_module("wiar_0")
class ZarrDatasetWiar(ZarrDataset):
    """WiAR: complex Intel-5300 CSI, 3 RX × 30 subcarriers, native 30--34 Hz."""

    raw_has_tx_axis = False
    N_SUB = 30
    TIMESTAMP_WRAP = 2**32

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, **kwargs):
        super().__init__(
            zarr_path=get_zarr_data_path("wiar_0"),
            data_list=data_list,
            time_downsample_mode=None,
            label_offset=label_offset,
            **kwargs,
        )
        self.chosen_subcarriers = _even_indices(self.N_SUB, subcarrier_num)

    def _load_timestamp(self, time_sel):
        values = np.asarray(self.timestamp[time_sel]).astype(np.int64)
        if len(values) > 1:
            delta = np.diff(values)
            wraps = np.concatenate(
                [[0], (np.abs(delta + self.TIMESTAMP_WRAP) < 1e8).astype(np.int64)]
            )
            values = values + np.cumsum(wraps) * self.TIMESTAMP_WRAP
        values = values - values[0]
        return torch.from_numpy(values.astype(np.float32))

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(
            sample_name,
            chosen_devices=chosen_devices,
            chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers,
        )


@DATASET.register_module("wifitad_0")
class ZarrDatasetWifiTad(ZarrDataset):
    """WiFiTAD with whole-recording SSL and annotated activity-segment views.

    Every 85-second recording contains three to five annotated activities.
    ``unit="recording"`` preserves that untrimmed sequence with label ``-1``;
    ``unit="segment"`` exposes the 2,114 official annotation intervals as
    ``<recording>#segN`` samples with their seven-class labels.  Split
    membership is still assigned at recording level, so segments from one
    recording can never leak across train/val/test.
    """

    csi_array_name = "csi_h2"
    raw_has_tx_axis = False
    N_SUB = 30
    SRC_HZ = 100

    def __init__(
        self,
        data_list=None,
        label_offset=-1,
        subcarrier_num=None,
        amp_scale="db",
        unit="recording",
        **kwargs,
    ):
        if unit not in {"recording", "segment"}:
            raise ValueError(
                f"WiFiTAD unit must be 'recording' or 'segment', got {unit!r}"
            )
        super().__init__(
            zarr_path=get_zarr_data_path("wifitad_0"),
            data_list=data_list,
            time_downsample_mode=None,
            label_offset=label_offset,
            **kwargs,
        )
        if amp_scale not in {"db", "linear"}:
            raise ValueError(f"amp_scale must be 'db' or 'linear', got {amp_scale!r}")
        self.unit = unit
        self.amp_scale = amp_scale
        self.chosen_subcarriers = _even_indices(self.N_SUB, subcarrier_num)
        self.recording_name_to_idx = {
            str(name): int(index) for name, index in dict(self.name_to_idx).items()
        }
        self.segment_offset = np.asarray(
            self.root["label_offset"][:], dtype=np.int64
        )
        self.segment_start = np.asarray(
            self.root["segment_start"][:], dtype=np.int64
        )
        self.segment_end = np.asarray(
            self.root["segment_end"][:], dtype=np.int64
        )
        self.segment_act_id = np.asarray(
            self.root["segment_act_id"][:], dtype=np.int64
        )
        self.segment_recording_idx = np.full(
            len(self.segment_start), -1, dtype=np.int64
        )
        if unit == "segment":
            segment_names = {}
            for recording_name, recording_idx in self.recording_name_to_idx.items():
                lo = int(self.segment_offset[recording_idx])
                hi = int(self.segment_offset[recording_idx + 1])
                for ordinal, segment_idx in enumerate(range(lo, hi)):
                    segment_names[f"{recording_name}#seg{ordinal}"] = segment_idx
                    self.segment_recording_idx[segment_idx] = recording_idx
            if (self.segment_recording_idx < 0).any():
                raise ValueError("WiFiTAD contains a segment not owned by any recording")
            self.name_to_idx = segment_names

        self._mis_ant = np.asarray(self.root["misfit_ant"][:], dtype=np.int64)
        self._mis_sub = np.asarray(self.root["misfit_sub"][:], dtype=np.int64)
        self._mis_time = np.asarray(self.root["misfit_time"][:], dtype=np.int64)
        self._mis_db = np.asarray(self.root["misfit_db"][:])

    @staticmethod
    def _db_from_h2(h2):
        return 10.0 * np.log10(np.maximum(h2, 1.0))

    def _absolute_bounds(self, local_idx: int) -> tuple[int, int]:
        if self.unit == "recording":
            recording_idx = int(local_idx)
            return (
                int(np.asarray(self.offset[recording_idx])),
                int(np.asarray(self.offset[recording_idx + 1])),
            )
        segment_idx = int(local_idx)
        recording_idx = int(self.segment_recording_idx[segment_idx])
        recording_start = int(np.asarray(self.offset[recording_idx]))
        return (
            recording_start + int(self.segment_start[segment_idx]),
            recording_start + int(self.segment_end[segment_idx]),
        )

    def get_sample_length(self, sample_name, chosen_devices=None):
        local_idx = int(self.name_to_idx[sample_name])
        start, end = self._absolute_bounds(local_idx)
        return end - start

    def _local_bounds(self, local_idx):
        return self._absolute_bounds(int(local_idx))

    def _load_device_sample(
        self,
        local_idx,
        chosen_antennas=None,
        chosen_subcarriers=None,
        output_time_range=None,
    ):
        start, end = self._absolute_bounds(int(local_idx))
        if end <= start:
            return None
        subcarriers = chosen_subcarriers or self.chosen_subcarriers
        time_slice = self._output_time_selection(
            start, end, output_time_range=output_time_range
        )
        time_sel = np.arange(
            time_slice.start,
            time_slice.stop,
            time_slice.step or 1,
        )
        values_h2 = np.asarray(
            self.csi.oindex[:, self._selector(subcarriers), time_sel],
            dtype=np.float64,
        )
        if self.amp_scale == "db":
            values = self._db_from_h2(values_h2)
            convert = lambda value: value
        else:
            values = np.sqrt(values_h2)
            convert = lambda value: np.power(10.0, np.float64(value) / 20.0)

        selected_start = int(time_sel[0])
        selected_end = int(time_sel[-1]) + 1
        lo = int(np.searchsorted(self._mis_time, selected_start))
        hi = int(np.searchsorted(self._mis_time, selected_end))
        selected = (
            None
            if subcarriers is None or isinstance(subcarriers, slice)
            else np.asarray(subcarriers)
        )
        for row in range(lo, hi):
            global_time = int(self._mis_time[row])
            time_pos = global_time - selected_start
            subcarrier = int(self._mis_sub[row])
            if isinstance(subcarriers, slice):
                sub_start = subcarriers.start or 0
                sub_stop = subcarriers.stop or self.N_SUB
                if not sub_start <= subcarrier < sub_stop:
                    continue
                sub_pos = subcarrier - sub_start
            elif selected is None:
                sub_pos = subcarrier
            else:
                positions = np.nonzero(selected == subcarrier)[0]
                if not len(positions):
                    continue
                sub_pos = int(positions[0])
            values[int(self._mis_ant[row]), sub_pos, time_pos] = convert(
                self._mis_db[row]
            )

        csi = torch.from_numpy(values.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        timestamp = torch.arange(csi.shape[-1], dtype=torch.float32) * (
            1e6 / self.SRC_HZ
        )
        return {"csi": csi, "timestamp": timestamp, "local_idx": local_idx}

    def _get_label(self, sample_name, ref_local_idx):
        if self.unit == "segment":
            return torch.tensor(
                int(self.segment_act_id[int(ref_local_idx)]) + self.label_offset,
                dtype=torch.long,
            )
        return torch.tensor(-1, dtype=torch.long)

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(
            sample_name,
            chosen_devices=chosen_devices,
            chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers,
        )


class _ZarrDatasetSignFiBase(ZarrDataset):
    """Shared loader for SignFi DL/UL 276-word and five-user 150-word stores."""

    raw_has_tx_axis = True
    N_SUB = 30
    SRC_HZ = 200

    def __init__(
        self,
        zarr_key,
        data_list=None,
        label_offset=-1,
        subcarrier_num=None,
        **kwargs,
    ):
        super().__init__(
            zarr_path=get_zarr_data_path(zarr_key),
            data_list=data_list,
            time_downsample_mode=None,
            label_offset=label_offset,
            **kwargs,
        )
        self.packet_scale = (
            self.root["packet_scale"] if "packet_scale" in self.root else None
        )
        self.chosen_subcarriers = _even_indices(self.N_SUB, subcarrier_num)

    def _load_device_sample(
        self,
        local_idx,
        chosen_antennas=None,
        chosen_subcarriers=None,
        output_time_range=None,
    ):
        result = super()._load_device_sample(
            local_idx,
            chosen_antennas,
            chosen_subcarriers,
            output_time_range=output_time_range,
        )
        if result is None or self.packet_scale is None:
            return result
        start = int(np.asarray(self.offset[local_idx]))
        end = int(np.asarray(self.offset[local_idx + 1]))
        time_sel = self._output_time_selection(
            start, end, output_time_range=output_time_range
        )
        scale = np.asarray(self.packet_scale[time_sel], dtype=np.float64)
        result["csi"] = (
            result["csi"].to(torch.float64) * torch.from_numpy(scale)
        ).to(torch.float32)
        return result

    def _load_timestamp(self, time_sel):
        count = (
            len(range(*time_sel.indices(self.csi.shape[-1])))
            if isinstance(time_sel, slice)
            else len(time_sel)
        )
        return torch.arange(count, dtype=torch.float32) * (1e6 / self.SRC_HZ)

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(
            sample_name,
            chosen_devices=chosen_devices,
            chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers,
        )


@DATASET.register_module("signfi_0")
class ZarrDatasetSignFiDl(_ZarrDatasetSignFiBase):
    csi_array_name = "csi_int8"

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, **kwargs):
        super().__init__(
            "signfi_0",
            data_list=data_list,
            label_offset=label_offset,
            subcarrier_num=subcarrier_num,
            **kwargs,
        )


@DATASET.register_module("signfi_1")
class ZarrDatasetSignFiUl(_ZarrDatasetSignFiBase):
    csi_array_name = "csi_int8"

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, **kwargs):
        super().__init__(
            "signfi_1",
            data_list=data_list,
            label_offset=label_offset,
            subcarrier_num=subcarrier_num,
            **kwargs,
        )


@DATASET.register_module("signfi_2")
class ZarrDatasetSignFi150(_ZarrDatasetSignFiBase):
    csi_array_name = "csi_f32"

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, **kwargs):
        super().__init__(
            "signfi_2",
            data_list=data_list,
            label_offset=label_offset,
            subcarrier_num=subcarrier_num,
            **kwargs,
        )


@DATASET.register_module("mmfi_0")
class ZarrDatasetMmFi(ZarrDataset):
    """MM-Fi WiFi branch: complex Atheros CSI, 3 RX × 114 subcarriers, 100 Hz."""

    csi_array_name = "csi"
    raw_has_tx_axis = False
    N_SUB = 114
    SRC_HZ = 100

    def __init__(self, data_list=None, label_offset=-1, subcarrier_num=None, **kwargs):
        super().__init__(
            zarr_path=get_zarr_data_path("mmfi_0"),
            data_list=data_list,
            time_downsample_mode=None,
            label_offset=label_offset,
            **kwargs,
        )
        self.chosen_subcarriers = _even_indices(self.N_SUB, subcarrier_num)

    def _load_timestamp(self, time_sel):
        count = (
            len(range(*time_sel.indices(self.csi.shape[-1])))
            if isinstance(time_sel, slice)
            else len(time_sel)
        )
        return torch.arange(count, dtype=torch.float32) * (1e6 / self.SRC_HZ)

    def get_sample(self, sample_name, chosen_devices=None, chosen_antennas=None, chosen_subcarriers=None):
        return super().form_sample(
            sample_name,
            chosen_devices=chosen_devices,
            chosen_antennas=chosen_antennas,
            chosen_subcarriers=chosen_subcarriers or self.chosen_subcarriers,
        )
