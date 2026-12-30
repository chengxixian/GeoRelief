# SPDX-License-Identifier: GPL-3.0-or-later
"""Map the logical tracking sequence to source frames, including a local full-rate replay."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class VideoFramePlan:
    first_index: int
    first_raw: int
    dense_end: int
    stride: int

    @classmethod
    def create(cls, first_index, stride, fps, *, after_raw=None, skip=0, dense_seconds=0,
               timestamps=None, total_raw=0):
        # Skip is expressed in normal tracking intervals, even during a second rewind.
        start = (first_index * stride if after_raw is None
                 else int(after_raw) + 1 + max(0, skip) * stride)
        end = start
        if dense_seconds and stride > 1 and after_raw is not None:
            end += max(1, round(dense_seconds * fps))
            if timestamps is not None and start < len(timestamps):
                t0 = float(timestamps[start])
                # Prefer exposure timing for VFR files. Fall back to fps if incomplete.
                if math.isfinite(t0):
                    for j in range(start + 1, len(timestamps)):
                        t = float(timestamps[j])
                        if not math.isfinite(t) or t <= timestamps[j - 1]:
                            break
                        if t >= t0 + dense_seconds * 1000:
                            end = j
                            break
            if total_raw > 0:
                end = max(start, min(end, total_raw))
        return cls(first_index, start, end, stride)

    @property
    def normal_start(self):
        return ((self.dense_end + self.stride - 1) // self.stride) * self.stride

    def source_index(self, index):
        offset = index - self.first_index
        dense_len = self.dense_end - self.first_raw
        if offset < dense_len:
            return self.first_raw + offset
        return self.normal_start + (offset - dense_len) * self.stride

    def is_dense(self, index):
        return self.first_index <= index < self.first_index + self.dense_end - self.first_raw

    def total(self, total_raw):
        if total_raw <= 0:
            return 0
        regular = max(0, total_raw - self.normal_start)
        return self.first_index + self.dense_end - self.first_raw + (regular + self.stride - 1) // self.stride

