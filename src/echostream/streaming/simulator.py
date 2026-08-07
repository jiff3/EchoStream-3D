"""Ordered forward or reverse simulation of processed volumetric slice acquisition."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from echostream.config import CorruptionSimulationSettings, EchoStreamConfig
from echostream.data.dataset import load_processed_case, make_slice_window
from echostream.quality.corruptions import StreamingCorruptionEngine
from echostream.types import CaseRecord, StreamFrame


class VolumeStreamSimulator:
    """Load one processed case and yield edge-padded five-slice acquisition frames."""

    def __init__(
        self,
        case: CaseRecord | str | Path,
        config: EchoStreamConfig | None = None,
        *,
        case_id: str | None = None,
        direction: str = "forward",
        frame_interval_ms: float | None = None,
        start_index: int | None = None,
        stop_index: int | None = None,
        corruption_profile: str | None = None,
        corruption_settings: CorruptionSimulationSettings | None = None,
        seed: int | None = None,
        yield_ground_truth: bool = True,
    ) -> None:
        """Load a case and configure ordering, timing, corruption, and slice bounds."""
        if isinstance(case, CaseRecord):
            self.case_id = case.case_id
            processed_path = case.image_path
        else:
            processed_path = Path(case).expanduser().resolve()
            self.case_id = case_id or processed_path.name.removesuffix(".npz")
        self.image, self.mask = load_processed_case(processed_path, mmap=True)
        self.volume_shape = (
            int(self.image.shape[0]),
            int(self.image.shape[1]),
            int(self.image.shape[2]),
        )
        self.window_size = 5
        if config is not None and config.stream.window_size != self.window_size:
            raise ValueError("VolumeStreamSimulator requires stream.window_size=5")
        if direction not in {"forward", "reverse"}:
            raise ValueError("direction must be 'forward' or 'reverse'")
        self.direction = direction
        configured_interval = 33.333 if config is None else config.stream.frame_interval_ms
        self.frame_interval_ms = (
            configured_interval if frame_interval_ms is None else frame_interval_ms
        )
        if self.frame_interval_ms < 0:
            raise ValueError("frame_interval_ms must be non-negative")
        self.start_index = start_index
        self.stop_index = stop_index
        self.yield_ground_truth = yield_ground_truth
        settings = (
            corruption_settings
            if corruption_settings is not None
            else config.corruption
            if config is not None
            else CorruptionSimulationSettings(enabled=False, profile="none")
        )
        selected_seed = seed if seed is not None else config.seed if config is not None else 0
        self.corruption_engine = StreamingCorruptionEngine(
            settings,
            seed=selected_seed,
            profile=corruption_profile,
        )
        self._indices = self._make_indices()

    def _make_indices(self) -> tuple[int, ...]:
        depth = self.volume_shape[0]
        if self.direction == "forward":
            start = 0 if self.start_index is None else self.start_index
            stop = depth if self.stop_index is None else self.stop_index
            if not 0 <= start < depth or not start < stop <= depth:
                raise ValueError(
                    f"Forward bounds must satisfy 0 <= start < stop <= {depth}; "
                    f"received start={start}, stop={stop}"
                )
            return tuple(range(start, stop))
        start = depth - 1 if self.start_index is None else self.start_index
        stop = -1 if self.stop_index is None else self.stop_index
        if not 0 <= start < depth or not -1 <= stop < start:
            raise ValueError(
                f"Reverse bounds must satisfy -1 <= stop < start < {depth}; "
                f"received start={start}, stop={stop}"
            )
        return tuple(range(start, stop, -1))

    def __len__(self) -> int:
        """Return the configured number of acquisition frames."""
        return len(self._indices)

    def __iter__(self) -> Iterator[StreamFrame]:
        """Yield deterministic frames, restarting the corruption RNG for each iteration."""
        self.corruption_engine.reset()
        center_offset = self.window_size // 2
        for step, slice_index in enumerate(self._indices):
            clean_window = make_slice_window(
                self.image,
                slice_index,
                self.window_size,
                padding_mode="edge",
            ).copy()
            corruption = self.corruption_engine.apply(clean_window, slice_index)
            observed_window = corruption.observed_window
            clean_center = clean_window[center_offset].copy()
            observed_center = observed_window[center_offset].copy()
            ground_truth = (
                self.mask[slice_index].astype(bool, copy=True) if self.yield_ground_truth else None
            )
            yield StreamFrame(
                case_id=self.case_id,
                index=slice_index,
                image=observed_center,
                window=observed_window,
                reference_mask=ground_truth,
                timestamp=step * self.frame_interval_ms / 1000.0,
                clean_window=clean_window,
                observed_window=observed_window,
                clean_center_slice=clean_center,
                observed_center_slice=observed_center,
                ground_truth=ground_truth,
                applied_corruptions=corruption.applied_corruptions,
                volume_shape=self.volume_shape,
            )
