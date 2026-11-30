"""smallobj — small-object detection and feature extraction from Sentinel-1 and Sentinel-2."""
from .cfar import ca_cfar, cfar_multiplier
from .objects import extract_objects
from .optical import rx_detector
from .fusion import match_detections
from .synthetic import make_sar_scene, make_optical_scene

__all__ = ["ca_cfar", "cfar_multiplier", "extract_objects", "rx_detector", "match_detections",
           "make_sar_scene", "make_optical_scene"]
__version__ = "0.1.0"
