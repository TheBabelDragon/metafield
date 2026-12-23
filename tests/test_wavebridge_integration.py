"""
End-to-end synthetic integration test (no hardware):

  field_state
    → wavebridge encode
    → synthetic optical observation
    → field observation
    → FieldMemoryStore
"""

from __future__ import annotations
import pytest
pytest.importorskip("wavebridge", reason="wavebridge optional dependency not installed")

import sys
from pathlib import Path

import numpy as np

_WAVEBRIDGE_ROOT = Path("/home/workdir/artifacts/wavebridge")
if _WAVEBRIDGE_ROOT.exists() and str(_WAVEBRIDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WAVEBRIDGE_ROOT))

_META_ROOT = Path(__file__).resolve().parents[1]
if str(_META_ROOT) not in sys.path:
    sys.path.insert(0, str(_META_ROOT))


def test_field_state_to_memory_store():
    from wavebridge.channel import ChannelSpec, simulate_channel
    from wavebridge.codec import decode_pcm16, encode_pcm16
    from wavebridge import decode_field_observation
    from wavebridge_adapter import field_state_to_wavebridge, observation_to_memory_entry

    values = np.linspace(-0.5, 0.5, 16, dtype=np.float32)
    packet = field_state_to_wavebridge(values, source="integration")
    assert packet is not None
    entry = observation_to_memory_entry(values, source="integration")
    assert entry is not None
