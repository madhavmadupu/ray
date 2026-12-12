import os
import sys
from unittest.mock import patch

import pytest

import ray
from ray._private.accelerators import AMDGPUAcceleratorManager
from ray._private.test_utils import mock_accelerator_detection


def test_visible_amd_gpu_ids(monkeypatch, shutdown_only):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1,2")
    with mock_accelerator_detection(AMDGPUAcceleratorManager, num_accelerators=4):
        ray.init()
        assert ray.available_resources()["GPU"] == 3


def test_visible_amd_gpu_type():
    with patch.object(
        AMDGPUAcceleratorManager,
        "_get_amd_device_ids",
        return_value=["0x74a1", "0x74a1", "0x74a1", "0x74a1"],
    ):
        assert (
            AMDGPUAcceleratorManager.get_current_node_accelerator_type()
            == "AMD-Instinct-MI300X-OAM"
        )


def test_visible_amd_gpu_type_bad_device_id():
    with patch.object(
        AMDGPUAcceleratorManager,
        "_get_amd_device_ids",
        return_value=["0x640f", "0x640f", "0x640f", "0x640f"],
    ):
        assert AMDGPUAcceleratorManager.get_current_node_accelerator_type() is None


def test_get_current_process_visible_accelerator_ids(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1,2")
    assert AMDGPUAcceleratorManager.get_current_process_visible_accelerator_ids() == [
        "0",
        "1",
        "2",
    ]

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,2,7")
    assert AMDGPUAcceleratorManager.get_current_process_visible_accelerator_ids() == [
        "0",
        "2",
        "7",
    ]

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    assert AMDGPUAcceleratorManager.get_current_process_visible_accelerator_ids() == []

    del os.environ["HIP_VISIBLE_DEVICES"]
    assert (
        AMDGPUAcceleratorManager.get_current_process_visible_accelerator_ids() is None
    )


def test_set_current_process_visible_accelerator_ids():
    AMDGPUAcceleratorManager.set_current_process_visible_accelerator_ids(["0"])
    env_var = AMDGPUAcceleratorManager.get_visible_accelerator_ids_env_var()
    assert os.environ[env_var] == "0"

    AMDGPUAcceleratorManager.set_current_process_visible_accelerator_ids(["0", "1"])
    assert os.environ[env_var] == "0,1"

    AMDGPUAcceleratorManager.set_current_process_visible_accelerator_ids(
        ["0", "1", "7"]
    )
    assert os.environ[env_var] == "0,1,7"

    del os.environ[env_var]


# amd-smi vram info from the #68615 node: RX 9060 XT and a Ryzen 9800X3D iGPU.
DGPU = {"id": 0x7590, "vram": {"vram_type": 22, "vram_vendor": "SAMSUNG"}}  # GDDR6
IGPU = {"id": 0x13C0, "vram": {"vram_type": 13, "vram_vendor": "UNKNOWN"}}  # DDR5
MI300X = {"id": 0x74A1, "vram": {"vram_type": 4, "vram_vendor": "HYNIX"}}  # HBM3
STRIX_HALO = {"id": 0x1586, "vram": {"vram_type": 31, "vram_vendor": "UNKNOWN"}}


@pytest.fixture
def mock_amdsmi(monkeypatch):
    """Mock the pyamdsmi shim with a list of devices in amd-smi index order."""
    import ray._private.thirdparty.pyamdsmi as pyamdsmi

    def _set(devices):
        monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(pyamdsmi, "smi_initialize", lambda: None)
        monkeypatch.setattr(pyamdsmi, "smi_shutdown", lambda: None)
        monkeypatch.setattr(pyamdsmi, "smi_get_device_count", lambda: len(devices))
        monkeypatch.setattr(pyamdsmi, "smi_get_device_id", lambda i: devices[i]["id"])
        monkeypatch.setattr(
            pyamdsmi, "smi_get_device_vram_info", lambda i: devices[i]["vram"]
        )

    return _set


@pytest.mark.parametrize(
    "devices,num,visible_ids",
    [
        ([DGPU, IGPU], 1, ["0"]),
        ([IGPU, DGPU], 1, ["1"]),  # iGPU enumerated first
        ([IGPU, MI300X, MI300X], 2, ["1", "2"]),
        ([DGPU, DGPU], 2, None),  # no iGPU: unchanged
        ([STRIX_HALO], 1, None),  # APU-only node keeps its integrated GPU
        ([IGPU, IGPU], 2, None),
        # Unknown VRAM info is treated as discrete, so nothing is dropped.
        ([DGPU, {"id": 0x13C0, "vram": None}], 2, None),
        # A non-dedicated vram_type alone is not enough without a missing vendor.
        (
            [DGPU, {"id": 0x1, "vram": {"vram_type": 0, "vram_vendor": "MICRON"}}],
            2,
            None,
        ),
    ],
)
def test_integrated_gpu_skipped_next_to_discrete(
    mock_amdsmi, devices, num, visible_ids
):
    mock_amdsmi(devices)
    assert AMDGPUAcceleratorManager.get_current_node_num_accelerators() == num
    assert (
        AMDGPUAcceleratorManager.get_current_process_visible_accelerator_ids()
        == visible_ids
    )


def test_integrated_gpu_respects_hip_visible_devices(mock_amdsmi, monkeypatch):
    mock_amdsmi([IGPU, DGPU])
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    assert AMDGPUAcceleratorManager.get_current_process_visible_accelerator_ids() == [
        "0"
    ]


def test_accelerator_type_skips_integrated_gpu(mock_amdsmi):
    # Before #68615 this read device_ids[0], the iGPU.
    mock_amdsmi([IGPU, MI300X])
    assert AMDGPUAcceleratorManager._get_amd_device_ids() == ["0x74a1"]
    assert (
        AMDGPUAcceleratorManager.get_current_node_accelerator_type()
        == "AMD-Instinct-MI300X-OAM"
    )


def test_amdsmi_unavailable(mock_amdsmi, monkeypatch):
    import ray._private.thirdparty.pyamdsmi as pyamdsmi

    mock_amdsmi([DGPU, IGPU])

    def _fail():
        raise ImportError("no amdsmi")

    monkeypatch.setattr(pyamdsmi, "smi_initialize", _fail)
    assert AMDGPUAcceleratorManager.get_current_node_num_accelerators() == 0
    assert (
        AMDGPUAcceleratorManager.get_current_process_visible_accelerator_ids() is None
    )
    assert AMDGPUAcceleratorManager.get_current_node_accelerator_type() is None


def test_mixed_node_gpu_resources(mock_amdsmi, shutdown_only):
    """A node with an iGPU and a dGPU advertises one GPU, and workers map Ray's
    GPU slot 0 to the dGPU's HIP index (the original visible IDs)."""
    mock_amdsmi([IGPU, DGPU])
    with mock_accelerator_detection(AMDGPUAcceleratorManager):
        ray.init()
        assert ray.cluster_resources()["GPU"] == 1
        assert ray._private.utils.get_visible_accelerator_ids()["GPU"] == ["1"]


if __name__ == "__main__":
    sys.exit(pytest.main(["-sv", __file__]))
