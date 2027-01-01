import unittest
from types import SimpleNamespace as NS
from leader_start_bounds import bounded_start_position


class StartBoundsTests(unittest.TestCase):
    def arm(self, mode='DEGREES'):
        return NS(bus=NS(calibration={'joint': NS(range_min=897, range_max=3236)},
                         motors={'joint': NS(norm_mode=NS(name=mode), model='sts3215')},
                         model_resolution_table={'sts3215': 4096}))

    def test_small_joint_endpoint_errors(self):
        for raw in [885, 891, 888, 897, 3236, 3246]:
            self.assertEqual(bounded_start_position(self.arm(), 'joint', raw), max(897, min(3236, raw)))

    def test_large_errors_and_whole_turn_are_rejected(self):
        for raw in [874, 3259, 4984, -3205]:
            with self.assertRaises(RuntimeError):
                bounded_start_position(self.arm(), 'joint', raw)

    def test_gripper_tolerance_does_not_hide_large_raw_error(self):
        self.assertEqual(bounded_start_position(self.arm('RANGE_0_100'), 'joint', 891), 897)
        with self.assertRaises(RuntimeError):
            bounded_start_position(self.arm('RANGE_0_100'), 'joint', 0)


if __name__ == '__main__':
    unittest.main()
