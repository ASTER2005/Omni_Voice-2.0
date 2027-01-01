"""
Brain/Device_Manager/devices.py
Maintains a registry of controllable devices and network topology.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DeviceInfo:
    device_id: str
    device_type: str
    capabilities: List[str] = field(default_factory=list)
    online: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class DeviceManager:
    """
    Tracks available devices and routes device-specific commands.
    """

    def __init__(self):
        self.devices: Dict[str, DeviceInfo] = {
            "local_pc": DeviceInfo(
                device_id="local_pc",
                device_type="workstation",
                capabilities=["get_time", "get_date", "system_status", "open_app", "remember_fact"],
                online=True,
            )
        }

    def register_device(self, device: DeviceInfo) -> None:
        self.devices[device.device_id] = device

    def get_device(self, device_id: str) -> Optional[DeviceInfo]:
        return self.devices.get(device_id)

    def is_available(self, device_id: str) -> bool:
        dev = self.devices.get(device_id)
        return bool(dev and dev.online)

    def list_online_devices(self) -> List[str]:
        return [d.device_id for d in self.devices.values() if d.online]
