"""Canonical dataset views for downstream classification.

The raw/derived loaders remain the source of truth for sample boundaries and
labels.  This module defines the *logical task* consumed by every downstream
head or comparison method:

* which source/derived stores belong to one task;
* which stores share one label vocabulary;
* which sample unit and split transformation are required.

Train/val/test membership is deliberately not embedded here or in a raw zarr.
It is materialized once by ``scripts/build_classification_split.py`` and then
reused by every method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


class ClassificationTaskError(ValueError):
    """Raised when a requested classification task is unknown or unavailable."""


@dataclass(frozen=True)
class ClassificationSource:
    """One physical source participating in a logical classification task."""

    source_key: str
    amp_key: str | None
    ratio_key: str | None = None
    split_key: str | None = None
    raw_loader_kwargs: tuple[tuple[str, object], ...] = ()
    # Source-faithful topology before subcarrier folding.  These values mirror
    # the native raw-Zarr contract and let downstream v2 runs avoid depending
    # on a legacy derived store merely to discover D/A.
    raw_device_count: int | None = None
    raw_links_per_device: int | None = None
    frequency_group_count: int = 1

    def raw_token_topology(self) -> tuple[int, int]:
        """Return ``(D, A_eff)`` for paper-v2 folded link tokens."""

        if self.raw_device_count is None or self.raw_links_per_device is None:
            raise ClassificationTaskError(
                f"source {self.source_key!r} has no registered raw topology"
            )
        if (
            self.raw_device_count < 1
            or self.raw_links_per_device < 1
            or self.frequency_group_count < 1
        ):
            raise ClassificationTaskError(
                f"invalid raw topology for {self.source_key!r}: "
                f"D={self.raw_device_count}, A={self.raw_links_per_device}, "
                f"G={self.frequency_group_count}"
            )
        return (
            int(self.raw_device_count),
            int(self.raw_links_per_device * self.frequency_group_count),
        )


@dataclass(frozen=True)
class ClassificationTask:
    """A canonical downstream label space and its physical data sources."""

    name: str
    sources: tuple[ClassificationSource, ...]
    num_classes: int
    label_space: str
    sample_unit: str = "sample"
    split_policy: str = "direct"
    max_clip_time: int | None = 3000
    aliases: tuple[str, ...] = ()
    paper_default: bool = True
    available: bool = True
    unavailable_reason: str | None = None
    note: str = ""

    @property
    def source_keys(self) -> tuple[str, ...]:
        return tuple(source.source_key for source in self.sources)

    def dataset_keys(self, representation: str = "amp") -> tuple[str, ...]:
        """Return the physical derived keys for one representation."""

        if not self.available:
            raise ClassificationTaskError(
                f"classification task {self.name!r} is unavailable: "
                f"{self.unavailable_reason or 'no classification view is registered'}"
            )
        if representation == "raw":
            return self.source_keys
        if representation not in {"amp", "ratio"}:
            raise ClassificationTaskError(
                f"unknown representation {representation!r}; expected 'raw', 'amp', or 'ratio'"
            )
        attr = f"{representation}_key"
        keys = tuple(getattr(source, attr) for source in self.sources)
        if any(key is None for key in keys):
            raise ClassificationTaskError(
                f"classification task {self.name!r} has no complete "
                f"{representation!r} representation"
            )
        return keys  # type: ignore[return-value]

    def classification_layout(
        self,
        representation: str = "amp",
        dataset_keys: Iterable[str] | None = None,
        *,
        allow_noncanonical: bool = False,
    ) -> dict[str, dict[str, object]]:
        """Build the explicit label-space layout consumed by ``DatasetUtils``.

        All sources in one logical task intentionally share ``label_space``.
        For ordinary single-source tasks this is equivalent to the historical
        offset rule.  For SignFi DL+UL it prevents the two 276-class stores from
        being incorrectly stacked into 552 disjoint classes.
        """

        canonical_keys = self.dataset_keys(representation)
        keys = tuple(dataset_keys) if dataset_keys is not None else canonical_keys
        if len(keys) != len(self.sources):
            raise ClassificationTaskError(
                f"task {self.name!r} expects {len(self.sources)} dataset key(s), got {len(keys)}"
            )
        if keys != canonical_keys and not allow_noncanonical:
            raise ClassificationTaskError(
                f"task {self.name!r} canonical {representation} view is {canonical_keys}, "
                f"not {keys}; register a separate classification task/view instead of "
                "silently changing the benchmark input"
            )
        layout = {
            key: {
                "label_space": self.label_space,
                "num_classes": self.num_classes,
                "source_key": source.source_key,
                "split_key": source.split_key or source.source_key,
                "sample_unit": self.sample_unit,
                "max_clip_time": self.max_clip_time,
            }
            for key, source in zip(keys, self.sources)
        }
        if representation == "raw":
            for key, source in zip(keys, self.sources):
                if source.raw_loader_kwargs:
                    layout[key]["loader_kwargs"] = dict(source.raw_loader_kwargs)
        return layout


def _source(
    source_key: str,
    amp_key: str | None,
    ratio_key: str | None = None,
    *,
    split_key: str | None = None,
    raw_loader_kwargs: tuple[tuple[str, object], ...] = (),
    raw_device_count: int,
    raw_links_per_device: int,
    frequency_group_count: int = 1,
):
    return ClassificationSource(
        source_key=source_key,
        amp_key=amp_key,
        ratio_key=ratio_key,
        split_key=split_key,
        raw_loader_kwargs=raw_loader_kwargs,
        raw_device_count=raw_device_count,
        raw_links_per_device=raw_links_per_device,
        frequency_group_count=frequency_group_count,
    )


# split_policy values are interpreted by scripts/build_classification_split.py:
#   direct                 copy the frozen source sample split;
#   labeled_only           copy it after dropping samples with negative labels;
#   recording_to_segment   expand each recording to its labeled segment names;
#   stratified_class       deterministic per-class 6:1:3 split.
CLASSIFICATION_TASKS: Mapping[str, ClassificationTask] = {
    "widar3": ClassificationTask(
        name="widar3",
        sources=(_source(
            "widar3_0",
            "widar3_0_amp_f16_sub3_ts200_v1",
            "widar3_0_ratio_f16_sub3_ts200_v1",
            raw_device_count=6,
            raw_links_per_device=3,
        ),),
        num_classes=9,
        label_space="widar3.activity9",
        aliases=("widar3_0",),
    ),
    "xrf55": ClassificationTask(
        name="xrf55",
        sources=(_source(
            "xrf55_0",
            "xrf55_0_amp_f16_sub3_idx2_v1",
            "xrf55_0_ratio_f16_sub3_idx2_v1",
            raw_device_count=3,
            raw_links_per_device=3,
        ),),
        num_classes=55,
        label_space="xrf55.activity55",
        aliases=("xrf55_0",),
    ),
    "wicv": ClassificationTask(
        name="wicv",
        sources=(_source(
            "wicv_0",
            "wicv_0_amp_f16_sub3_ts200_v1",
            raw_device_count=3,
            raw_links_per_device=3,
        ),),
        num_classes=10,
        label_space="wicv.activity10",
        aliases=("wicv_0",),
    ),
    "wimans": ClassificationTask(
        name="wimans",
        sources=(_source(
            "wimans_0",
            "wimans_0_amp_f16_sub3_v1",
            split_key="wimans_0__single",
            raw_device_count=1,
            raw_links_per_device=9,
        ),),
        num_classes=9,
        label_space="wimans.single_person_activity9",
        split_policy="labeled_only",
        aliases=("wimans_0",),
        note="Only recordings containing exactly one active person have a class label.",
    ),
    "octonet": ClassificationTask(
        name="octonet",
        sources=(_source(
            "octonet_0",
            "octonet_0_amp_f16_sub3_v1",
            raw_device_count=4,
            raw_links_per_device=2,
        ),),
        num_classes=64,
        label_space="octonet.activity64",
        sample_unit="segment",
        split_policy="grouped_stratified_class",
        aliases=("octonet_0",),
        note="All segments from one recording stay in the same split.",
    ),
    "xrfv2": ClassificationTask(
        name="xrfv2",
        sources=(_source(
            "xrfv2_0",
            "xrfv2_0_amp_f16_sub3_seg_v1",
            split_key="xrfv2_0__segment",
            raw_loader_kwargs=(("unit", "segment"),),
            raw_device_count=3,
            raw_links_per_device=3,
        ),),
        num_classes=30,
        label_space="xrfv2.activity30",
        sample_unit="segment",
        split_policy="recording_to_segment",
        aliases=("xrfv2_0",),
        note="The SSL unit is a recording; classification uses labeled action segments.",
    ),
    "exposing": ClassificationTask(
        name="exposing",
        sources=(_source(
            "exposing_0",
            "exposing_0_amp_f16_sub3band4_v1",
            raw_device_count=3,
            raw_links_per_device=4,
            frequency_group_count=4,
        ),),
        num_classes=12,
        label_space="exposing.activity12",
        split_policy="stratified_class",
        aliases=("exposing_0",),
        note="Seven recordings per class require deterministic class-stratified splitting.",
    ),
    "wigitation": ClassificationTask(
        name="wigitation",
        sources=(_source(
            "wigitation_0",
            "wigitation_0_amp_f16_sub3_v1",
            raw_device_count=4,
            raw_links_per_device=9,
        ),),
        num_classes=15,
        label_space="wigitation.activity_location15",
        aliases=("wigitation_0",),
    ),
    "csida": ClassificationTask(
        name="csida",
        sources=(_source(
            "csida_0",
            "csida_0_amp_f16_sub3_v1",
            raw_device_count=1,
            raw_links_per_device=3,
        ),),
        num_classes=6,
        label_space="csida.gesture6",
        aliases=("csida_0", "csi301"),
    ),
    "ntufi": ClassificationTask(
        name="ntufi",
        sources=(_source(
            "ntufi_har_0",
            "ntufi_har_0_amp_f16_sub3_v1",
            raw_device_count=1,
            raw_links_per_device=3,
        ),),
        num_classes=6,
        label_space="ntufi.activity6",
        aliases=("ntufi_har_0", "ntu-fi"),
    ),
    "mmfi": ClassificationTask(
        name="mmfi",
        sources=(_source(
            "mmfi_0",
            "mmfi_0_amp_f16_sub3_v1",
            raw_device_count=1,
            raw_links_per_device=3,
        ),),
        num_classes=27,
        label_space="mmfi.activity27",
        aliases=("mmfi_0", "mm-fi"),
    ),
    "signfi276": ClassificationTask(
        name="signfi276",
        sources=(
            _source(
                "signfi_0",
                "signfi_0_amp_f16_sub3_v1",
                raw_device_count=1,
                raw_links_per_device=9,
            ),
            _source(
                "signfi_1",
                "signfi_1_amp_f16_sub3_v1",
                raw_device_count=1,
                raw_links_per_device=9,
            ),
        ),
        num_classes=276,
        label_space="signfi.word276",
        split_policy="stratified_class",
        aliases=("signfi01", "signfi_01"),
        note="DL and UL are independent acquisitions with the same exact 276-word vocabulary.",
    ),
    "signfi_dl": ClassificationTask(
        name="signfi_dl",
        sources=(_source(
            "signfi_0",
            "signfi_0_amp_f16_sub3_v1",
            raw_device_count=1,
            raw_links_per_device=9,
        ),),
        num_classes=276,
        label_space="signfi.word276",
        split_policy="stratified_class",
        aliases=("signfi_0",),
        paper_default=False,
        note="Direction-only diagnostic; paper comparisons should use signfi276.",
    ),
    "signfi_ul": ClassificationTask(
        name="signfi_ul",
        sources=(_source(
            "signfi_1",
            "signfi_1_amp_f16_sub3_v1",
            raw_device_count=1,
            raw_links_per_device=9,
        ),),
        num_classes=276,
        label_space="signfi.word276",
        split_policy="stratified_class",
        aliases=("signfi_1",),
        paper_default=False,
        note="Direction-only diagnostic; paper comparisons should use signfi276.",
    ),
    "signfi150": ClassificationTask(
        name="signfi150",
        sources=(_source(
            "signfi_2",
            "signfi_2_amp_f16_sub3_v1",
            raw_device_count=1,
            raw_links_per_device=9,
        ),),
        num_classes=150,
        label_space="signfi.word150",
        split_policy="stratified_class",
        aliases=("signfi_2",),
        paper_default=False,
        available=False,
        unavailable_reason=(
            "excluded from the canonical SignFi classification task by project protocol; "
            "classification uses signfi_0 + signfi_1 with their shared 276-word vocabulary"
        ),
        note="Retained only as an explicit rejection entry; do not classify or merge it.",
    ),
    "wiar": ClassificationTask(
        name="wiar",
        sources=(_source(
            "wiar_0",
            "wiar_0_amp_f16_sub3_v1",
            raw_device_count=1,
            raw_links_per_device=3,
        ),),
        num_classes=16,
        label_space="wiar.activity16",
        aliases=("wiar_0",),
    ),
    "war": ClassificationTask(
        name="war",
        sources=(_source(
            "war_0",
            "war_0_amp_f16_sub3_seg_v1",
            split_key="war_0__segment",
            raw_loader_kwargs=(("unit", "segment"),),
            raw_device_count=1,
            raw_links_per_device=3,
        ),),
        num_classes=7,
        label_space="war.activity7",
        sample_unit="segment",
        split_policy="recording_to_segment",
        aliases=("war_0",),
        note="Each recording is mostly idle; classification uses the annotated activity segment.",
    ),
    "wifitad": ClassificationTask(
        name="wifitad",
        sources=(_source(
            "wifitad_0",
            "wifitad_0_amp_f16_sub3_seg_v1",
            split_key="wifitad_0__segment",
            raw_loader_kwargs=(("unit", "segment"),),
            raw_device_count=1,
            raw_links_per_device=1,
        ),),
        num_classes=7,
        label_space="wifitad.activity7",
        sample_unit="segment",
        split_policy="recording_to_segment",
        aliases=("wifitad_0",),
        note=(
            "Classification uses all 2,114 official annotation intervals; "
            "recording membership is inherited to prevent segment leakage."
        ),
    ),
}


def _alias_table() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for name, task in CLASSIFICATION_TASKS.items():
        for alias in (name, *task.aliases):
            previous = aliases.setdefault(alias, name)
            if previous != name:
                raise RuntimeError(
                    f"classification task alias {alias!r} is ambiguous: {previous!r} vs {name!r}"
                )
    return aliases


CLASSIFICATION_TASK_ALIASES = _alias_table()


def resolve_classification_task(name: str, *, require_available: bool = True) -> ClassificationTask:
    """Resolve a canonical task name or a backwards-compatible source-key alias."""

    canonical = CLASSIFICATION_TASK_ALIASES.get(name)
    if canonical is None:
        choices = ", ".join(sorted(CLASSIFICATION_TASKS))
        raise ClassificationTaskError(
            f"unknown classification task {name!r}; canonical choices: {choices}"
        )
    task = CLASSIFICATION_TASKS[canonical]
    if require_available and not task.available:
        raise ClassificationTaskError(
            f"classification task {task.name!r} is unavailable: {task.unavailable_reason}"
        )
    return task


def benchmark_classification_tasks() -> tuple[ClassificationTask, ...]:
    """Return the frozen default task set used by paper and baseline comparisons."""

    return tuple(
        task
        for task in CLASSIFICATION_TASKS.values()
        if task.available and task.paper_default
    )
