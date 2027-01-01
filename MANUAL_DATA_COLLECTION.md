# Manual bimanual data collection

This workflow records up to 100 separate LeRobot v3 episodes in one interactive session. Each episode has a five-minute safety limit. It never merges into the formal training dataset automatically.

## Before recording

The previous run failed because right Follower motor ID 6 (the gripper) reported an overload. Power-cycle the right Follower before the next attempt. Do not proceed if the preflight reports an overload, a missing motor, a failed torque read/write, fewer than six joints per arm, or fewer than 60 frames from any camera.

## One-command workflow

```bash
cd /home/tyler/Documents/ChatGPT/fyp
./record_colored_tubes.sh
```

The first run creates a timestamped persistent collection and stores its path in `datasets_raw/.current_colored_tubes_collection`. Later runs read `meta/info.json`, print the number of saved episodes and the next episode number, and resume that same dataset instead of restarting at episode 1.

To intentionally create a separate collection:

```bash
./record_colored_tubes.sh --new-session
```

Before connecting hardware, the script prints for example:

```text
CURRENT_DATASET: .../so101_colored_tubes_collection_20261108_213000
SAVED_EPISODES: 7
NEXT_EPISODE: 8
```

The command performs these operations in order:

1. Reads each Leader 30 times.
2. Forces both Followers' 12 motors to `Torque_Enable=0` and reads the values back.
3. Reads 60 concurrent frames from `scene`, `left_wrist`, and `right_wrist`.
4. Writes a labeled, 180-degree-rotated camera montage under `runtime_checks/`.
5. Waits for any key before connecting the robot and starting episode 1.
6. Records each episode at 30 FPS for at most 300 seconds and opens live Rerun.
7. On normal exit, error, or Ctrl-C, forces torque off again and requires `ALL_12_DISABLED True`.

Episode workflow:

1. During an episode, press `n` or Right Arrow to finish that episode.
2. The terminal prints the completed episode number and enters an unrecorded reset phase. Repositioning objects during this phase is not saved.
3. Press `n` or Right Arrow again to save the completed episode and immediately begin the next numbered episode.

Recording controls:

- `n` or Right Arrow while recording: finish the current episode.
- `n` or Right Arrow while resetting: save it and start the next episode.
- `r` or Left Arrow while recording: mark the episode for discard and enter the reset phase; press `n` after resetting to start its replacement.
- `r` or Left Arrow while resetting: discard the completed episode and immediately start its replacement.
- `q` or Escape while recording: save the frames recorded so far as an episode and stop the session.
- `q` or Escape while resetting: save the completed episode and stop the session.
- `Ctrl-C`: emergency abort; do not treat the unfinished in-memory episode as valid.
- `Ctrl-C`: emergency exit followed by the mandatory shutdown check.

If the final check cannot print `ALL_12_DISABLED True`, cut power to both Followers before touching the robot.

If a UVC camera briefly disconnects and receives a new `/dev/videoN` number, the preflight releases all three handles, waits for the stable `/dev/v4l/by-path/` links, and retries the complete concurrent test up to three times. Recording still does not start unless all three cameras reach exactly 60 frames in the same attempt.

The script does not delete source data, split episodes, merge datasets, upload to Hugging Face, or start training.
