"""Sensors: read-only devices that see items. Pure geometry here; the simulator feeds them item poses.

A sensor is a machine of kind ``sensor`` in the layout; its ``params["sensor"]`` names its type in
``SENSORS`` (``photo_eye``, ``zone``).
"""

from .base import SENSORS, ItemPoses, Sensor, make_sensor
from .photo_eye import PhotoEye, beam_hits
from .zone import Zone

__all__ = ["SENSORS", "ItemPoses", "PhotoEye", "Sensor", "Zone", "beam_hits", "make_sensor"]
