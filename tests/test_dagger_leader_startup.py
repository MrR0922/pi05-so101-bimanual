import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from dagger_safe_handover import install
from lerobot.teleoperators.so_leader import SOLeader
import lerobot.rollout.strategies.dagger as dagger


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.originals = (SOLeader.configure, dagger.DAggerStrategy.run,
                          dagger.DAggerStrategy._apply_transition, dagger.teleop_smooth_move_to)
        install()

    def tearDown(self):
        (SOLeader.configure, dagger.DAggerStrategy.run,
         dagger.DAggerStrategy._apply_transition, dagger.teleop_smooth_move_to) = self.originals

    def test_existing_position_mode_is_not_rewritten(self):
        bus = Mock(motors={'shoulder_lift': object()})
        bus.read.return_value = 0
        SOLeader.configure(SimpleNamespace(bus=bus))
        bus.disable_torque.assert_called_once()
        bus.configure_motors.assert_called_once()
        bus.write.assert_not_called()

    def test_wrong_mode_requires_explicit_recovery(self):
        bus = Mock(motors={'shoulder_lift': object()})
        bus.read.return_value = 1
        with self.assertRaisesRegex(RuntimeError, '禁止自动重置坐标'):
            SOLeader.configure(SimpleNamespace(bus=bus))
        bus.configure_motors.assert_not_called()
        bus.write.assert_not_called()


if __name__ == '__main__':
    unittest.main()
