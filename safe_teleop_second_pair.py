#!/usr/bin/env python3
"""Safe wrapped teleoperation entry point for the second SO-101 pair."""

import safe_teleop_first_pair as teleop


teleop.LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5121181-if00"
teleop.FOLLOWER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5120741-if00"
teleop.LEADER_ID = "so101_leader_2"
teleop.FOLLOWER_ID = "so101_follower_2"


if __name__ == "__main__":
    teleop.main()
