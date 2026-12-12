import logging
import os
from typing import List, Optional, Tuple

from ray._private.accelerators.accelerator import AcceleratorManager
from ray._private.ray_constants import env_bool

logger = logging.getLogger(__name__)

HIP_VISIBLE_DEVICES_ENV_VAR = "HIP_VISIBLE_DEVICES"
NOSET_HIP_VISIBLE_DEVICES_ENV_VAR = "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES"

amd_product_dict = {
    "0x66a1": "AMD-Instinct-MI50",
    "0x738c": "AMD-Instinct-MI100",
    "0x7408": "AMD-Instinct-MI250X",
    "0x740c": "AMD-Instinct-MI250X-MI250",
    "0x740f": "AMD-Instinct-MI210",
    "0x74a0": "AMD-Instinct-MI300A",
    "0x74a1": "AMD-Instinct-MI300X-OAM",
    "0x74a2": "AMD-Instinct-MI308X-OAM",
    "0x74a9": "AMD-Instinct-MI300X-HF",
    "0x74a5": "AMD-Instinct-MI325X-OAM",
    "0x75a0": "AMD-Instinct-MI350X-OAM",
    "0x75a3": "AMD-Instinct-MI355X-OAM",
    "0x6798": "AMD-Radeon-R9-200-HD-7900",
    "0x6799": "AMD-Radeon-HD-7900",
    "0x679A": "AMD-Radeon-HD-7900",
    "0x679B": "AMD-Radeon-HD-7900",
}

# amd-smi vram_type values of dedicated VRAM: HBM..HBM4 (1-6), GDDR1..GDDR7 (17-23).
# Compared as raw ints: AmdSmiVramType has no member for some values (e.g. 13 = DDR5)
# and raises ValueError on exactly the integrated GPUs we need to detect.
_DISCRETE_VRAM_TYPES = frozenset([1, 2, 3, 4, 5, 6, 17, 18, 19, 20, 21, 22, 23])


def _is_integrated_gpu(vram_info) -> bool:
    """True if the GPU uses system memory: a non-dedicated VRAM type and no VRAM
    vendor (there are no VRAM chips). Unknown info counts as discrete."""
    if not vram_info:
        return False
    vendor = str(vram_info.get("vram_vendor", "")).strip().upper()
    return vram_info.get("vram_type") not in _DISCRETE_VRAM_TYPES and vendor in (
        "",
        "UNKNOWN",
        "N/A",
    )


class AMDGPUAcceleratorManager(AcceleratorManager):
    """AMD GPU accelerators."""

    @staticmethod
    def get_resource_name() -> str:
        return "GPU"

    @staticmethod
    def get_visible_accelerator_ids_env_var() -> str:
        if (
            HIP_VISIBLE_DEVICES_ENV_VAR not in os.environ
            and "ROCR_VISIBLE_DEVICES" in os.environ
        ):
            raise RuntimeError(
                f"Please use {HIP_VISIBLE_DEVICES_ENV_VAR} instead of ROCR_VISIBLE_DEVICES"
            )

        return HIP_VISIBLE_DEVICES_ENV_VAR

    @staticmethod
    def get_current_process_visible_accelerator_ids() -> Optional[List[str]]:
        amd_visible_devices = os.environ.get(
            AMDGPUAcceleratorManager.get_visible_accelerator_ids_env_var(), None
        )

        if amd_visible_devices is None:
            # On a node that mixes integrated and discrete GPUs, expose only the
            # discrete ones, as if HIP_VISIBLE_DEVICES listed them.
            all_indices, usable = AMDGPUAcceleratorManager._get_usable_device_indices()
            if usable is None or len(usable) == len(all_indices):
                return None
            return [str(i) for i in usable]

        if amd_visible_devices == "":
            return []

        if amd_visible_devices == "NoDevFiles":
            return []

        return list(amd_visible_devices.split(","))

    @staticmethod
    def get_current_node_num_accelerators() -> int:
        _, usable = AMDGPUAcceleratorManager._get_usable_device_indices()
        return len(usable or [])

    @staticmethod
    def _get_usable_device_indices() -> Tuple[List[int], Optional[List[int]]]:
        """Return (all amd-smi device indices, indices Ray should use).

        Integrated GPUs are skipped when the node also has a discrete GPU, so
        num_gpus=1 work never lands on, e.g., a Ryzen iGPU next to a Radeon card.
        A node with only integrated GPUs (APU, Strix Halo) keeps all of them.
        The usable list is None if amd-smi is unavailable.
        """
        import ray._private.thirdparty.pyamdsmi as pyamdsmi

        try:
            pyamdsmi.smi_initialize()
            all_indices = list(range(pyamdsmi.smi_get_device_count()))
            usable = [
                i
                for i in all_indices
                if not _is_integrated_gpu(pyamdsmi.smi_get_device_vram_info(i))
            ]
        except Exception:
            return [], None
        finally:
            try:
                pyamdsmi.smi_shutdown()
            except Exception:
                pass

        if usable and len(usable) < len(all_indices):
            # debug, not info: this runs at node start and once per worker.
            logger.debug(
                "Ignoring integrated AMD GPU(s) %s because the node has discrete "
                "GPU(s) %s. Set HIP_VISIBLE_DEVICES to override.",
                sorted(set(all_indices) - set(usable)),
                usable,
            )
        return all_indices, usable or all_indices

    @staticmethod
    def get_current_node_accelerator_type() -> Optional[str]:
        try:
            device_ids = AMDGPUAcceleratorManager._get_amd_device_ids()
            if device_ids is None:
                return None
            return AMDGPUAcceleratorManager._gpu_name_to_accelerator_type(device_ids[0])
        except Exception:
            return None

    @staticmethod
    def _gpu_name_to_accelerator_type(name):
        if name is None:
            return None
        try:
            match = amd_product_dict[name]
            return match
        except Exception:
            return None

    @staticmethod
    def validate_resource_request_quantity(
        quantity: float,
    ) -> Tuple[bool, Optional[str]]:
        return (True, None)

    @staticmethod
    def set_current_process_visible_accelerator_ids(
        visible_amd_devices: List[str],
    ) -> None:
        if env_bool(NOSET_HIP_VISIBLE_DEVICES_ENV_VAR, False):
            return

        os.environ[
            AMDGPUAcceleratorManager.get_visible_accelerator_ids_env_var()
        ] = ",".join([str(i) for i in visible_amd_devices])

    @staticmethod
    def _get_amd_device_ids() -> List[str]:
        """Get the list of GPU IDs of the usable GPUs (integrated GPUs are
        skipped next to discrete ones, see _get_usable_device_indices).
        Example:
            On a node with 2x MI210 GPUs
            pyamdsmi library python bindings
            return: ['0x740f', '0x740f']
        Returns:
            A list of strings containing GPU IDs
        """
        import ray._private.thirdparty.pyamdsmi as pyamdsmi

        _, usable = AMDGPUAcceleratorManager._get_usable_device_indices()
        if usable is None:
            return None

        device_ids = []
        try:
            pyamdsmi.smi_initialize()
            for i in usable:
                did = pyamdsmi.smi_get_device_id(i)
                if did >= 0:
                    device_ids.append(hex(did))
        except Exception:
            return None
        finally:
            try:
                pyamdsmi.smi_shutdown()
            except Exception:
                pass

        return device_ids
