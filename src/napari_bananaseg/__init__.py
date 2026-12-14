"""BananaSeg: prompt-driven 2D/3D segmentation in napari, powered by Nano Banana 3."""

from ._segment import SegmentationSettings, segment_slice, segment_volume

__version__ = "0.1.0"
__all__ = ["SegmentationSettings", "segment_slice", "segment_volume"]
