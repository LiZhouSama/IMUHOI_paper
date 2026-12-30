"""Sensor ingestion, Windows relay, mock simulation, and SensorHub exports."""

from __future__ import annotations

from .hub import SensorHub
from .mock_replay import MOCK_ACTIONS, MockSensorPlayer
from .relay_server import (
    RELAY_HEADER_STRUCT,
    RELAY_MAGIC,
    STREAM_HEARTBEAT,
    STREAM_SHUTDOWN,
    STREAM_TB100_RAW,
    STREAM_XSENS_UDP,
    QpcClockMapper,
    RelayServer,
    pack_relay_frame,
)
from .tb100_serial import (
    DirectSerialReader,
    TB100StreamDecoder,
    Uint32TimestampUnwrapper,
    modbus_crc16,
    pack_tb100_frame,
)
from .xsens_udp import (
    BODY_SEGMENTS,
    FINGER_SEGMENTS,
    MvnHeader,
    MvnPacketError,
    MvnStreamDecoder,
    XsensUdpReceiver,
    pack_mxtp02_datagram,
    pack_mxtp23_datagram,
    parse_datagram,
)

__all__ = [
    "BODY_SEGMENTS",
    "FINGER_SEGMENTS",
    "DirectSerialReader",
    "MOCK_ACTIONS",
    "MockSensorPlayer",
    "MvnHeader",
    "MvnPacketError",
    "MvnStreamDecoder",
    "QpcClockMapper",
    "RELAY_HEADER_STRUCT",
    "RELAY_MAGIC",
    "RelayServer",
    "STREAM_HEARTBEAT",
    "STREAM_SHUTDOWN",
    "STREAM_TB100_RAW",
    "STREAM_XSENS_UDP",
    "SensorHub",
    "TB100StreamDecoder",
    "Uint32TimestampUnwrapper",
    "XsensUdpReceiver",
    "modbus_crc16",
    "pack_mxtp02_datagram",
    "pack_mxtp23_datagram",
    "pack_relay_frame",
    "pack_tb100_frame",
    "parse_datagram",
]
