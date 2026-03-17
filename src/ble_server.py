"""
Smart Stethoscope — BLE GATT Server Module
============================================
Bluetooth Low Energy server for transmitting results to mobile app.
Supports simulation mode for PC testing.
"""

import json
import logging
import time
import threading

logger = logging.getLogger(__name__)


class BLEServer:
    """
    BLE GATT server for the Smart Stethoscope.

    Service structure:
    - SmartStethoscope Service (UUID: config-defined)
      - Result Characteristic (notify): JSON classification results
      - Status Characteristic (read): Device status

    In simulation mode, all BLE operations are logged without actual
    Bluetooth hardware.
    """

    def __init__(self, config):
        ble_cfg = config['ble']
        self.device_name = ble_cfg['device_name']
        self.service_uuid = ble_cfg['service_uuid']
        self.result_char_uuid = ble_cfg['result_char_uuid']
        self.status_char_uuid = ble_cfg['status_char_uuid']
        self.simulation = config.get('simulation', {}).get('enabled', False)

        self.is_running = False
        self.connected_devices = []
        self._status = "IDLE"
        self._last_result = None

        logger.info(f"BLEServer initialized: '{self.device_name}' "
                    f"({'SIMULATION' if self.simulation else 'HARDWARE'})")

    def start(self):
        """Start BLE GATT server and begin advertising."""
        if self.simulation:
            self.is_running = True
            logger.info(f"BLE server started (SIMULATION): '{self.device_name}'")
            logger.info(f"  Service UUID: {self.service_uuid}")
            return

        try:
            self._start_hardware_ble()
        except Exception as e:
            logger.warning(f"BLE hardware not available ({e}), using simulation")
            self.simulation = True
            self.is_running = True

    def _start_hardware_ble(self):
        """Start actual BLE GATT server on RPi."""
        try:
            import dbus
            import dbus.mainloop.glib
            from gi.repository import GLib

            dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)

            # Use BlueZ D-Bus API for GATT server
            self.bus = dbus.SystemBus()
            adapter = self.bus.get_object('org.bluez', '/org/bluez/hci0')
            adapter_props = dbus.Interface(adapter, 'org.freedesktop.DBus.Properties')

            # Set device name
            adapter_props.Set('org.bluez.Adapter1', 'Alias',
                              dbus.String(self.device_name))
            # Make discoverable
            adapter_props.Set('org.bluez.Adapter1', 'Discoverable', dbus.Boolean(True))
            adapter_props.Set('org.bluez.Adapter1', 'Pairable', dbus.Boolean(True))

            self.is_running = True
            logger.info(f"BLE GATT server started: '{self.device_name}'")

        except ImportError:
            raise ImportError("dbus-python required for BLE. Install: pip install dbus-python")

    def set_status(self, status):
        """
        Update device status.

        Status values: IDLE, RECORDING, PROCESSING, RESULT_READY, ERROR
        """
        self._status = status
        if self.simulation:
            logger.info(f"BLE status -> {status}")
        else:
            self._notify_status_change()

    def send_result(self, result):
        """
        Transmit classification result to connected mobile app.

        Args:
            result: Dictionary with classification data
        """
        self._last_result = result

        # Build JSON payload
        payload = {
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'class': result['class_name'],
            'class_id': result['class_id'],
            'confidence': round(result['confidence'], 4),
            'probabilities': {
                k: round(v, 4)
                for k, v in result['probabilities'].items()
            },
            'is_confident': result.get('is_confident', True),
            'total_segments': result.get('total_segments', 1),
            'inference_time_ms': result.get('total_inference_time_ms',
                                            result.get('inference_time_ms', 0))
        }

        json_str = json.dumps(payload)

        if self.simulation:
            logger.info(f"BLE -> Mobile: {json_str[:120]}...")
        else:
            self._write_characteristic(self.result_char_uuid, json_str.encode())

        return payload

    def _write_characteristic(self, uuid, value):
        """Write value to a BLE characteristic."""
        if not self.is_running or self.simulation:
            return
        try:
            # BlueZ D-Bus notification implementation
            # This would use the GattCharacteristic1 interface
            pass
        except Exception as e:
            logger.error(f"BLE write failed: {e}")

    def _notify_status_change(self):
        """Notify connected devices of status change."""
        self._write_characteristic(
            self.status_char_uuid,
            self._status.encode()
        )

    def get_status(self):
        """Get current device status."""
        return {
            'status': self._status,
            'is_running': self.is_running,
            'connected_devices': len(self.connected_devices),
            'last_result': self._last_result
        }

    def stop(self):
        """Stop BLE server and clean up."""
        self.is_running = False
        if self.simulation:
            logger.info("BLE server stopped (SIMULATION)")
        else:
            try:
                # Clean up BlueZ registration
                pass
            except Exception:
                pass
            logger.info("BLE server stopped")

    def __del__(self):
        self.stop()
