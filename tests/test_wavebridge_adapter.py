"""Unit tests for the MetaField ↔ WaveBridge adapter."""

from __future__ import annotations
import pytest
pytest.importorskip("wavebridge", reason="wavebridge optional dependency not installed")

import sys
from pathlib import Path

import numpy as np

# Allow local wavebridge clone
_WAVEBRIDGE_ROOT = Path("/home/workdir/artifacts/wavebridge")
if _WAVEBRIDGE_ROOT.exists() and str(_WAVEBRIDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WAVEBRIDGE_ROOT))

# Metafield root
_META_ROOT = Path(__file__).resolve().parents[1]
if str(_META_ROOT) not in sys.path:
    sys.path.insert(0, str(_META_ROOT))


def test_field_state_to_wavebridge():
    from wavebridge_adapter import field_state_to_wavebridge
    from wavebridge.bridge import FieldPacket

    values = np.array([0.1, -0.3, 0.7], dtype=np.float32)
    packet = field_state_to_wavebridge(
        values, source="metafield", metadata={"body_id": "stub-01"}
    )
    assert isinstance(packet, FieldPacket)
    assert packet.weight_count == 3
    assert packet.metadata.get("source") == "metafield"
    assert packet.metadata.get("body_id") == "stub-01"


def test_wavebridge_observation_to_field():
    from wavebridge import encode_field_state, decode_field_observation
    from wavebridge_adapter import wavebridge_observation_to_field

    state = np.linspace(-1, 1, 20, dtype=np.float32)
    packet = encode_field_state(state, source="test")
    # synthetic observation path depends on wavebridge codec API
    field = wavebridge_observation_to_field(packet)
    assert field is not None


def test_observation_to_memory_entry():
    from wavebridge_adapter import observation_to_memory_entry

    entry = observation_to_memory_entry(
        np.array([0.0, 0.5, -0.5], dtype=np.float32),
        source="unit",
    )
    assert entry is not None
