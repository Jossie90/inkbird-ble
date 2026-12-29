"""Tests for IDT-34c-B GATT notify support (issue #230)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from bleak.backends.device import BLEDevice
from bleak.exc import BleakError
from bluetooth_data_tools import monotonic_time_coarse
from habluetooth import BluetoothServiceInfoBleak

from inkbird_ble import INKBIRDBluetoothDeviceData, Model
from inkbird_ble.parser import (
    IDT_34C_B_BATTERY_UUID,
    IDT_34C_B_COMMAND_UUID,
    IDT_34C_B_NOTIFY_UUID,
    _crc8,
    _idt_34c_b_clock_frame,
    _idt_34c_b_login_frame,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID

    from sensor_state_data import SensorUpdate


def _service_info(name: str = "IDT-34c-B") -> BluetoothServiceInfoBleak:
    return BluetoothServiceInfoBleak(
        name=name,
        manufacturer_data={},
        service_uuids=["0000ff00-0000-1000-8000-00805f9b34fb"],
        address="A4:C1:38:81:F1:4C",
        rssi=-50,
        service_data={},
        source="local",
        device=BLEDevice(name=name, address="A4:C1:38:81:F1:4C", details={}),
        time=monotonic_time_coarse(),
        advertisement=None,
        connectable=True,
        tx_power=0,
        raw=None,
    )


def test_idt_34c_b_detected_by_name() -> None:
    """The IDT-34c-B carries no manufacturer data, so it is matched by name.

    Its advertisement only contains the local name and the ff00 service UUID;
    detection therefore happens before the manufacturer-data guard in
    ``_start_update``. The match must be case-insensitive.
    """
    parser = INKBIRDBluetoothDeviceData()
    parser.update(_service_info("IDT-34c-B"))
    assert parser.device_type is Model.IDT_34C_B
    assert parser.uses_notify is True


@pytest.mark.asyncio
async def test_notify_idt_34c_b_temperature_decode() -> None:
    """Decode the live ff01 capture from issue #230.

    Capture ``6A 03 FE 7F FE 7F 87 03 FE 7F FE 7F 7F`` (two probes plugged):

    * probe 1 = 0x036A = 874 -> 87.4 F -> 30.8 C
    * probe 4 = 0x0387 = 903 -> 90.3 F -> 32.4 C
    * probes 2/3 = 0x7FFE (unplugged) -> ``None``

    The battery is read from the standard 2a19 characteristic before the
    notification subscription, so it appears in the same update.
    """
    updates: list[SensorUpdate] = []

    def _update_callback(update: SensorUpdate) -> None:
        updates.append(update)

    parser = INKBIRDBluetoothDeviceData(Model.IDT_34C_B, {}, _update_callback, None)
    service_info = _service_info()
    parser.update(service_info)
    assert parser.uses_notify is True

    capture = bytes.fromhex("6a03fe7ffe7f8703fe7ffe7f7f")

    async def start_notify_mock(
        uuid: UUID, callback: Callable[[UUID, bytes], None]
    ) -> None:
        callback(uuid, capture)

    async def read_gatt_char_mock(uuid: UUID) -> bytes:
        assert uuid == IDT_34C_B_BATTERY_UUID
        return b"\x55"  # 85 %

    mock_client = MagicMock(
        start_notify=start_notify_mock,
        read_gatt_char=read_gatt_char_mock,
        write_gatt_char=AsyncMock(),
        disconnect=AsyncMock(),
    )
    with patch("inkbird_ble.parser.establish_connection", return_value=mock_client):
        await parser.async_start(
            service_info,
            BLEDevice(address="A4:C1:38:81:F1:4C", name="IDT-34c-B", details={}),
        )
        await asyncio.sleep(0)
        await parser.async_stop()

    assert updates, "expected a temperature update"
    values: dict[str, Any] = {
        key.key: value.native_value for key, value in updates[-1].entity_values.items()
    }
    assert values["temperature_probe_1"] == 30.8
    assert values["temperature_probe_2"] is None
    assert values["temperature_probe_3"] is None
    assert values["temperature_probe_4"] == 32.4
    assert "temperature_probe_5" not in values
    assert values["battery"] == 85


@pytest.mark.asyncio
async def test_notify_idt_34c_b_battery_read_failure_still_emits_temps() -> None:
    """A failed battery read must not abort the temperature update."""
    updates: list[SensorUpdate] = []

    def _update_callback(update: SensorUpdate) -> None:
        updates.append(update)

    parser = INKBIRDBluetoothDeviceData(Model.IDT_34C_B, {}, _update_callback, None)
    service_info = _service_info()
    parser.update(service_info)

    capture = bytes.fromhex("6a03fe7ffe7f8703fe7ffe7f7f")

    async def start_notify_mock(
        uuid: UUID, callback: Callable[[UUID, bytes], None]
    ) -> None:
        callback(uuid, capture)

    mock_client = MagicMock(
        start_notify=start_notify_mock,
        read_gatt_char=AsyncMock(side_effect=BleakError("no battery char")),
        write_gatt_char=AsyncMock(),
        disconnect=AsyncMock(),
    )
    with patch("inkbird_ble.parser.establish_connection", return_value=mock_client):
        await parser.async_start(
            service_info,
            BLEDevice(address="A4:C1:38:81:F1:4C", name="IDT-34c-B", details={}),
        )
        await asyncio.sleep(0)
        await parser.async_stop()

    values: dict[str, Any] = {
        key.key: value.native_value for key, value in updates[-1].entity_values.items()
    }
    assert values["temperature_probe_1"] == 30.8
    assert "battery" not in values


@pytest.mark.asyncio
async def test_notify_idt_34c_b_battery_empty_read_omits_battery() -> None:
    """An empty 2a19 read logs and omits battery, but temps still emit."""
    updates: list[SensorUpdate] = []

    def _update_callback(update: SensorUpdate) -> None:
        updates.append(update)

    parser = INKBIRDBluetoothDeviceData(Model.IDT_34C_B, {}, _update_callback, None)
    service_info = _service_info()
    parser.update(service_info)

    capture = bytes.fromhex("6a03fe7ffe7f8703fe7ffe7f7f")

    async def start_notify_mock(
        uuid: UUID, callback: Callable[[UUID, bytes], None]
    ) -> None:
        callback(uuid, capture)

    mock_client = MagicMock(
        start_notify=start_notify_mock,
        read_gatt_char=AsyncMock(return_value=b""),
        write_gatt_char=AsyncMock(),
        disconnect=AsyncMock(),
    )
    with patch("inkbird_ble.parser.establish_connection", return_value=mock_client):
        await parser.async_start(
            service_info,
            BLEDevice(address="A4:C1:38:81:F1:4C", name="IDT-34c-B", details={}),
        )
        await asyncio.sleep(0)
        await parser.async_stop()

    values: dict[str, Any] = {
        key.key: value.native_value for key, value in updates[-1].entity_values.items()
    }
    assert values["temperature_probe_1"] == 30.8
    assert "battery" not in values


@pytest.mark.asyncio
async def test_notify_idt_34c_b_implausible_battery_dropped() -> None:
    """An implausible (>100%) first battery byte is dropped; temps still emit."""
    updates: list[SensorUpdate] = []

    def _update_callback(update: SensorUpdate) -> None:
        updates.append(update)

    parser = INKBIRDBluetoothDeviceData(Model.IDT_34C_B, {}, _update_callback, None)
    service_info = _service_info()
    parser.update(service_info)

    capture = bytes.fromhex("6a03fe7ffe7f8703fe7ffe7f7f")

    async def start_notify_mock(
        uuid: UUID, callback: Callable[[UUID, bytes], None]
    ) -> None:
        callback(uuid, capture)

    mock_client = MagicMock(
        start_notify=start_notify_mock,
        read_gatt_char=AsyncMock(return_value=b"\xff"),  # 255% -> implausible
        write_gatt_char=AsyncMock(),
        disconnect=AsyncMock(),
    )
    with patch("inkbird_ble.parser.establish_connection", return_value=mock_client):
        await parser.async_start(
            service_info,
            BLEDevice(address="A4:C1:38:81:F1:4C", name="IDT-34c-B", details={}),
        )
        await asyncio.sleep(0)
        await parser.async_stop()

    values: dict[str, Any] = {
        key.key: value.native_value for key, value in updates[-1].entity_values.items()
    }
    assert values["temperature_probe_1"] == 30.8
    assert "battery" not in values


@pytest.mark.asyncio
async def test_notify_idt_34c_b_battery_timeout_still_emits_temps() -> None:
    """A TimeoutError on the battery read must not abort the temperature update."""
    updates: list[SensorUpdate] = []

    def _update_callback(update: SensorUpdate) -> None:
        updates.append(update)

    parser = INKBIRDBluetoothDeviceData(Model.IDT_34C_B, {}, _update_callback, None)
    service_info = _service_info()
    parser.update(service_info)

    capture = bytes.fromhex("6a03fe7ffe7f8703fe7ffe7f7f")

    async def start_notify_mock(
        uuid: UUID, callback: Callable[[UUID, bytes], None]
    ) -> None:
        callback(uuid, capture)

    mock_client = MagicMock(
        start_notify=start_notify_mock,
        read_gatt_char=AsyncMock(side_effect=TimeoutError()),
        write_gatt_char=AsyncMock(),
        disconnect=AsyncMock(),
    )
    with patch("inkbird_ble.parser.establish_connection", return_value=mock_client):
        await parser.async_start(
            service_info,
            BLEDevice(address="A4:C1:38:81:F1:4C", name="IDT-34c-B", details={}),
        )
        await asyncio.sleep(0)
        await parser.async_stop()

    values: dict[str, Any] = {
        key.key: value.native_value for key, value in updates[-1].entity_values.items()
    }
    assert values["temperature_probe_1"] == 30.8
    assert "battery" not in values


@pytest.mark.asyncio
async def test_notify_idt_34c_b_without_update_callback() -> None:
    """A notification with no update callback set is dropped without error."""
    parser = INKBIRDBluetoothDeviceData(Model.IDT_34C_B, {})
    service_info = _service_info()
    parser.update(service_info)

    capture = bytes.fromhex("6a03fe7ffe7f8703fe7ffe7f7f")

    async def start_notify_mock(
        uuid: UUID, callback: Callable[[UUID, bytes], None]
    ) -> None:
        callback(uuid, capture)

    mock_client = MagicMock(
        start_notify=start_notify_mock,
        read_gatt_char=AsyncMock(return_value=b"\x55"),
        write_gatt_char=AsyncMock(),
        disconnect=AsyncMock(),
    )
    with patch("inkbird_ble.parser.establish_connection", return_value=mock_client):
        await parser.async_start(
            service_info,
            BLEDevice(address="A4:C1:38:81:F1:4C", name="IDT-34c-B", details={}),
        )
        await asyncio.sleep(0)
        await parser.async_stop()


# Exchanges captured between the vendor app and two sessions of a real
# IDT-34c-B: https://www.sciencemadness.org/whisper/viewthread.php?tid=161392
@pytest.mark.parametrize(
    ("challenge", "response"),
    [
        ("0ad248c2515e", "fca600c45b2a69cd"),
        ("29c6751ef005", "fc5603135c2a693f"),
    ],
)
def test_login_frame_matches_captures(challenge: str, response: str) -> None:
    """The login response reproduces what the device accepted."""
    expected = bytes.fromhex(response)
    millis = int.from_bytes(expected[1:3], "little")
    seconds = int.from_bytes(expected[3:7], "little")
    frame = _idt_34c_b_login_frame(bytes.fromhex(challenge), seconds * 1000 + millis)
    assert frame == expected


def test_clock_frame_matches_capture() -> None:
    """The clock frame reproduces the one sent by the vendor app."""
    assert _idt_34c_b_clock_frame(0x692A5BC9 * 1000 + 0x01B8) == bytes.fromhex(
        "19c95b2a69b801"
    )


class FakeThermometer:
    """An IDT-34c-B that only keeps logged in connections."""

    def __init__(
        self, *, rejections: int = 0, silent: bool = False, notifies: bool = False
    ) -> None:
        self.frame = bytes.fromhex("6a03fe7ffe7f8703fe7ffe7f7f")
        self.battery = 85
        self.rejections = rejections
        self.silent = silent
        self.notifies = notifies
        self.challenges = 0
        self.logged_in = False
        self.clock_set = False
        self.button_requested = False
        self.reads = 0
        self.callbacks: dict[UUID, Callable[[Any, bytearray], None]] = {}
        self.disconnected: Callable[[Any], None] | None = None

    def set_disconnected_callback(self, callback: Callable[[Any], None]) -> None:
        self.disconnected = callback

    async def disconnect(self) -> None:
        self.callbacks.clear()

    async def start_notify(
        self, uuid: UUID, callback: Callable[[Any, bytearray], None]
    ) -> None:
        self.callbacks[uuid] = callback
        if self.notifies and uuid == IDT_34C_B_NOTIFY_UUID:
            callback(None, bytearray(self.frame))

    async def read_gatt_char(self, uuid: UUID) -> bytearray:
        if uuid == IDT_34C_B_BATTERY_UUID:
            return bytearray((self.battery,))
        assert uuid == IDT_34C_B_NOTIFY_UUID
        self.reads += 1
        return bytearray(self.frame)

    def _reply(self, data: bytes) -> None:
        self.callbacks[IDT_34C_B_COMMAND_UUID](None, bytearray(data))

    async def write_gatt_char(self, uuid: UUID, data: bytes, response: bool) -> None:
        assert uuid == IDT_34C_B_COMMAND_UUID
        assert response is False  # ff02 only offers write without response
        if self.silent:
            return
        if data[0] == 0xFB:
            self.challenges += 1
            self.challenge = bytes((self.challenges, 2, 3, 4, 5, 6))
            self._reply(b"\xfb" + self.challenge)
        elif data[0] == 0xFC:
            check = bytes(
                (_crc8(data[1:7], 0xD5, 0), _crc8(self.challenge, 0x9B, 0xFF))
            )
            valid = data[7] == _crc8(data[1:7] + check, 0xD5, 0)
            if valid and self.challenges > self.rejections:
                self.logged_in = True
                self._reply(b"\xfc\x00")
            else:
                self._reply(b"\xfc\xee")
        elif data[0] == 0xFD:
            self.button_requested = True
            self.logged_in = True
            self._reply(b"\xfd")
        elif data[0] == 0x19:
            self.clock_set = self.logged_in


async def _wait_for(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(2):
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.001)


async def _start(
    device: FakeThermometer, updates: list[SensorUpdate]
) -> INKBIRDBluetoothDeviceData:
    parser = INKBIRDBluetoothDeviceData(Model.IDT_34C_B, {}, updates.append, None)
    service_info = _service_info()
    parser.update(service_info)
    await parser.async_start(service_info, service_info.device)
    return parser


def _values(update: SensorUpdate) -> dict[str, Any]:
    return {key.key: value.native_value for key, value in update.entity_values.items()}


@pytest.mark.asyncio
async def test_session_logs_in_and_reads_silent_device() -> None:
    """Temperatures arrive after login even if ff01 never notifies (issue #266)."""
    device = FakeThermometer()
    updates: list[SensorUpdate] = []
    with (
        patch("inkbird_ble.parser.establish_connection", return_value=device),
        patch("inkbird_ble.parser.IDT_34C_B_READ_INTERVAL", 0),
    ):
        parser = await _start(device, updates)
        await _wait_for(lambda: device.reads > 2)
        await parser.async_stop()
    assert device.logged_in
    assert device.clock_set
    assert not device.button_requested
    values = _values(updates[-1])
    assert values["temperature_probe_1"] == 30.8
    assert values["temperature_probe_2"] is None
    assert values["temperature_probe_4"] == 32.4
    assert values["battery"] == 85


@pytest.mark.asyncio
async def test_session_does_not_read_while_notifying() -> None:
    """A fresh notification makes the explicit read unnecessary."""
    device = FakeThermometer(notifies=True)
    updates: list[SensorUpdate] = []
    with patch("inkbird_ble.parser.establish_connection", return_value=device):
        parser = await _start(device, updates)
        await _wait_for(lambda: IDT_34C_B_BATTERY_UUID in device.callbacks)
        device.callbacks[IDT_34C_B_BATTERY_UUID](None, bytearray(b"\x32"))
        device.callbacks[IDT_34C_B_NOTIFY_UUID](None, bytearray(device.frame))
        await parser.async_stop()
    assert device.reads == 0
    assert _values(updates[-1])["battery"] == 50


@pytest.mark.asyncio
@pytest.mark.parametrize(("rejections", "button"), [(1, False), (99, True)])
async def test_session_retries_rejected_login(rejections: int, button: bool) -> None:
    """A rejected login uses a new challenge, then falls back to the button."""
    device = FakeThermometer(rejections=rejections)
    updates: list[SensorUpdate] = []
    with patch("inkbird_ble.parser.establish_connection", return_value=device):
        parser = await _start(device, updates)
        await _wait_for(lambda: bool(updates))
        await parser.async_stop()
    assert device.challenges == (3 if button else 2)
    assert device.button_requested is button
    assert device.clock_set


@pytest.mark.asyncio
async def test_session_reads_without_login() -> None:
    """A device that ignores the login still gets its readings published."""
    device = FakeThermometer(silent=True)
    updates: list[SensorUpdate] = []
    with (
        patch("inkbird_ble.parser.establish_connection", return_value=device),
        patch("inkbird_ble.parser.IDT_34C_B_REPLY_TIMEOUT", 0.01),
    ):
        parser = await _start(device, updates)
        await _wait_for(lambda: bool(updates))
        await parser.async_stop()
    assert _values(updates[-1])["temperature_probe_1"] == 30.8


@pytest.mark.asyncio
@pytest.mark.parametrize("silent", [True, False])
async def test_session_ends_on_disconnect(silent: bool) -> None:
    """A dropped link ends the session, also while the login is pending."""
    device = FakeThermometer(silent=silent)
    with patch("inkbird_ble.parser.establish_connection", return_value=device):
        parser = await _start(device, [])
        expected = IDT_34C_B_COMMAND_UUID if silent else IDT_34C_B_BATTERY_UUID
        await _wait_for(lambda: expected in device.callbacks)
        assert device.disconnected is not None
        device.disconnected(device)
        await _wait_for(lambda: not device.callbacks)
        await parser.async_stop()


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        # read from a logged in device whose display showed the same value
        ("ac02fe7ffe7ffe7ffe7ffe7f7f", [20.2, None, None, None]),
        # 11-byte variant with the same first four slots
        ("6a03fe7ffe7f8703000000", [30.8, None, None, 32.4]),
        # -10.0 F on probe 1
        ("9cfffe7ffe7ffe7ffe7ffe7f7f", [-23.3, None, None, None]),
        # one bit off the unplugged marker: corrupt, dropped whole
        ("6a03ff7ffe7f8703fe7ffe7f7f", None),
    ],
)
def test_frame_variants(frame: str, expected: list[float | None] | None) -> None:
    """Both frame lengths decode; an impossible temperature drops the frame."""
    updates: list[SensorUpdate] = []
    parser = INKBIRDBluetoothDeviceData(Model.IDT_34C_B, {}, updates.append, None)
    parser.update(_service_info())
    parser._notify_idt_34c_b(None, bytearray.fromhex(frame))  # noqa: SLF001
    if expected is None:
        assert updates == []
        return
    values = _values(updates[-1])
    assert [values[f"temperature_probe_{n}"] for n in range(1, 5)] == expected
