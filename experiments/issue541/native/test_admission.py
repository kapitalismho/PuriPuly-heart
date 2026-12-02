from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from device import device_gates, match_adapter, selected_vulkan
from limits import MIB, SUSTAINED_AVAILABLE_BYTES, SUSTAINED_COMMIT_BYTES, admission_limits, pressure_since

LISTED = "Available devices:\n  Vulkan0: Large GPU (24560 MiB, 21000 MiB free)\n  Vulkan1: Small GPU (2048 MiB, 1900 MiB free)\n"
LUID = "luid_0x00000000_0x00000001"
MATCHED = LUID + "_phys_0"


class AdmissionTests(unittest.TestCase):
    def test_low_selected_device_cannot_borrow_other_devices_capacity(self):
        gpu = selected_vulkan(LISTED, "Vulkan1")
        self.assertEqual(gpu["name"], "Small GPU")
        dxgi = {"name": "Small GPU", "capacity_bytes": 2048 * MIB, "luid": LUID}
        _, blocked = device_gates(gpu, dxgi, 0, [MATCHED], None, admission_limits("vulkan")[2])
        self.assertEqual(len(blocked), 2)
        self.assertTrue(any("Vulkan free memory" in reason for reason in blocked))
        self.assertTrue(any("WDDM dedicated headroom" in reason for reason in blocked))

    def test_vulkan_and_wddm_are_independent_gates(self):
        gpu = selected_vulkan(LISTED, "Vulkan0")
        dxgi = {"name": "Large GPU", "capacity_bytes": 25000 * MIB, "luid": LUID}
        required = admission_limits("vulkan")[2]
        _, blocked = device_gates(gpu, dxgi, gpu["capacity_bytes"] - required + 1, [MATCHED], None, required)
        self.assertEqual(blocked, ["selected adapter WDDM dedicated headroom below requirement"])
        state, blocked = device_gates({**gpu, "free_bytes": required - 1}, dxgi, 0, [MATCHED], None, required)
        self.assertGreaterEqual(state["wddm_dedicated_headroom_bytes"], required)
        self.assertEqual(blocked, ["selected package Vulkan free memory below requirement"])

    def test_counter_and_selected_alias_fail_closed_then_correct_alias_progresses(self):
        gpu = selected_vulkan(LISTED, "Vulkan0")
        dxgi = {"name": "Large GPU", "capacity_bytes": 25000 * MIB, "luid": LUID}
        required = admission_limits("26b")[2]
        for usage, instances in [(None, [MATCHED]), (0, []), (0, [MATCHED, LUID + "_phys_1"]),
                                 (0, [MATCHED, MATCHED]), (0, [MATCHED, LUID + "_malformed"])]:
            with self.subTest(usage=usage, instances=instances):
                _, blocked = device_gates(gpu, dxgi, usage, instances, MATCHED, required)
                self.assertEqual(blocked, ["selected adapter WDDM dedicated-use counter unavailable or ambiguous"])
        _, blocked = device_gates(gpu, dxgi, 0, [MATCHED], LUID + "_phys_1", required)
        self.assertEqual(blocked, ["requested WDDM adapter does not match selected Vulkan device"])
        state, blocked = device_gates(gpu, dxgi, 0, [MATCHED], MATCHED, required)
        self.assertFalse(blocked)
        self.assertEqual(state["adapter"], MATCHED)

    def test_duplicate_dxgi_names_resolved_by_physical_device_luid(self):
        gpu = selected_vulkan(LISTED, "Vulkan0")
        real = {"name": "Large GPU", "capacity_bytes": 25000 * MIB, "luid": LUID}
        duplicate = {**real, "luid": LUID[:-1] + "2"}
        self.assertIs(match_adapter(gpu, [(gpu["name"], LUID, 1, True)], [duplicate, real]), real)
        with self.assertRaisesRegex(RuntimeError, "does not uniquely map"):
            match_adapter(gpu, [(gpu["name"], LUID, 1, True)], [duplicate])
        with self.assertRaisesRegex(RuntimeError, "not uniquely identified"):
            selected_vulkan(LISTED, "Vulkan9")

    def test_hidden_invalid_luid_with_same_name_is_also_ambiguous(self):
        gpu = selected_vulkan("  Vulkan0: Large GPU (24560 MiB, 21000 MiB free)", "Vulkan0")
        dxgi = {"name": "Large GPU", "capacity_bytes": 25000 * MIB, "luid": LUID}
        valid = (gpu["name"], LUID, 1, True)
        invalid = ("  large   gpu ", "luid_0x00000000_0x00000000", 0, False)
        for physical in ([valid, invalid], [invalid, valid], [invalid]):
            with self.subTest(physical=physical), self.assertRaisesRegex(RuntimeError, "unique single-node"):
                match_adapter(gpu, physical, [dxgi])
        self.assertIs(match_adapter(gpu, [("Other GPU", invalid[1], 0, False), valid], [dxgi]), dxgi)

    def test_shared_floors_and_sustained_reset(self):
        self.assertEqual(admission_limits("cpu"), (7_586_385_920, 4_147_097_600, 0))
        self.assertEqual(admission_limits("vulkan"), (5_355_872_256, 4_496_846_848, 3_391_639_552))
        self.assertEqual(admission_limits("26b"), (16_000_000_000, 19_548_730_009, 9_234_179_686))
        floor_ram, floor_commit = SUSTAINED_AVAILABLE_BYTES, SUSTAINED_COMMIT_BYTES
        started = pressure_since(None, 0.0, floor_ram - 1, floor_commit)
        self.assertEqual(started, 0.0)
        self.assertEqual(pressure_since(started, 7.0, floor_ram, floor_commit - 1), 0.0)
        self.assertIsNone(pressure_since(started, 8.0, floor_ram, floor_commit))


if __name__ == "__main__":
    unittest.main()
