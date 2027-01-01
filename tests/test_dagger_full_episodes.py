import contextlib
import json
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import dagger_full_episodes as full
import lerobot.rollout.strategies.dagger as d


class FakeDataset:
    def __init__(self, root):
        self.root = root
        (root / 'meta').mkdir()
        self.frames = []
        self.saved = []

    @property
    def num_episodes(self):
        return len(self.saved)

    def add_frame(self, frame):
        self.frames.append(frame)

    def has_pending_frames(self):
        return bool(self.frames)

    def save_episode(self):
        self.saved.append(self.frames)
        self.frames = []


class FullEpisodeTests(unittest.TestCase):
    def test_same_episode_spans_autonomous_and_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = FakeDataset(Path(tmp))
            events = NS(phase=d.DAggerPhase.AUTONOMOUS, stop_recording=threading.Event(),
                        upload_requested=threading.Event(), attempt_outcomes=queue.SimpleQueue(), reset=Mock())
            sequence = iter([(d.DAggerPhase.AUTONOMOUS, None),
                             (d.DAggerPhase.CORRECTING, None),
                             (d.DAggerPhase.PAUSED, True),
                             (d.DAggerPhase.AUTONOMOUS, None),
                             (d.DAggerPhase.PAUSED, False)])

            def transition():
                old = events.phase
                new, outcome = next(sequence)
                events.phase = new
                if outcome is not None:
                    events.attempt_outcomes.put(outcome)
                return (old, new) if old != new else None

            events.consume_transition = transition
            timer = Mock()
            timer.section.side_effect = lambda name: contextlib.nullcontext()
            processors = NS(robot_observation_processor=lambda obs: obs,
                            teleop_action_processor=lambda args: {'joint.pos': 1},
                            robot_action_processor=lambda args: args[0])
            strategy = NS(_engine=Mock(), _events=events, _episode_lock=threading.Lock(),
                          _needs_push=threading.Event(), config=NS(num_episodes=2),
                          _interpolator=NS(multiplier=1, reset=Mock(), needs_new_action=lambda: True,
                                           emitted_policy_action=True),
                          _apply_transition=Mock(), _log_telemetry=Mock(),
                          _process_observation_and_notify=lambda p, o: o,
                          _handle_warmup=lambda *a: False)
            ctx = NS(runtime=NS(cfg=NS(fps=30, duration=0, use_torch_compile=False,
                                      dataset=NS(single_task='test task')),
                                shutdown_event=threading.Event()),
                     hardware=NS(robot_wrapper=Mock(get_observation=Mock(return_value={'state': 0})),
                                 teleop=Mock(get_action=Mock(return_value={'joint.pos': 1}))),
                     data=NS(dataset=dataset, dataset_features={}), processors=processors)
            original = d.DAggerStrategy._run_continuous
            original_keyboard = d._init_dagger_keyboard
            try:
                full.install()
                with patch.object(d, 'CycleTimer', return_value=timer), \
                     patch.object(d, 'VideoEncodingManager', side_effect=lambda ds: contextlib.nullcontext()), \
                     patch.object(d, 'build_dataset_frame', side_effect=lambda f, x, prefix: {prefix: x}), \
                     patch.object(d, 'send_next_action', return_value={'joint.pos': 1}):
                    d.DAggerStrategy._run_continuous(strategy, ctx)
            finally:
                d.DAggerStrategy._run_continuous = original
                d._init_dagger_keyboard = original_keyboard
            self.assertEqual(len(dataset.saved), 2)
            self.assertEqual([[bool(f['intervention'][0]) for f in ep] for ep in dataset.saved],
                             [[False, True], [False]])
            rows = [json.loads(s) for s in (Path(tmp) / 'meta/recap_episode_outcomes.jsonl').read_text().splitlines()]
            self.assertEqual([r['success'] for r in rows], [True, False])
            self.assertTrue(all(r['terminated'] and not r['truncated'] for r in rows))
            self.assertEqual([r['frames'] for r in rows], [2, 1])
            self.assertEqual([r['episode_index'] for r in rows], [0, 1])

    def test_interrupted_attempt_is_not_success_or_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = FakeDataset(Path(tmp))
            ds.add_frame({'intervention': False})
            strategy = NS(_episode_lock=threading.Lock(), _needs_push=threading.Event())
            counts = dict(frames=1, intervention_frames=0)
            self.assertTrue(full.save_attempt(strategy, ds, None, 'exception', counts))
            self.assertFalse(full.save_attempt(strategy, ds, True, 'operator_label', counts))
            rows = [json.loads(s) for s in (Path(tmp) / 'meta/recap_episode_outcomes.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertIsNone(rows[0]['success'])
            self.assertTrue(rows[0]['truncated'])
            self.assertFalse(rows[0]['terminated'])


if __name__ == '__main__':
    unittest.main()
