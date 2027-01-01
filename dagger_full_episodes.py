"""Task-boundary DAgger recording, preserving autonomous and correction frames."""

import json
import logging
import os
import queue
import time
from pathlib import Path

LOG = logging.getLogger(__name__)
MODE = 'full_task_v1'


def save_attempt(strategy, dataset, outcome, reason, counts):
    """Only explicit operator outcomes mark a trajectory as terminated."""
    if not dataset.has_pending_frames():
        LOG.warning('当前任务没有待保存帧，未生成空 episode。')
        return False
    index = dataset.num_episodes
    row = dict(episode_index=index, success=outcome,
               terminated=outcome is not None, truncated=outcome is None,
               reason=reason, frames=counts['frames'],
               intervention_frames=counts['intervention_frames'])
    with strategy._episode_lock:
        dataset.save_episode()
        path = Path(dataset.root) / 'meta' / 'recap_episode_outcomes.jsonl'
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    strategy._needs_push.set()
    LOG.info('第 %d 段已保存：%s，共 %d 帧（人工接管 %d 帧）。',
             index + 1, {True: '成功', False: '失败', None: '未完成，需审核'}[outcome],
             counts['frames'], counts['intervention_frames'])
    counts.update(frames=0, intervention_frames=0)
    return True


def install():
    import lerobot.rollout.strategies.dagger as d

    def keyboard(events, cfg):
        events.attempt_outcomes = queue.SimpleQueue()

        def dispatch(name):
            if name == 'esc':
                events.stop_recording.set()
            elif name.lower() in ('s', 'f'):
                events.attempt_outcomes.put(name.lower() == 's')
            elif name == cfg.upload:
                events.upload_requested.set()
            elif name == cfg.pause_resume:
                events.request_transition('pause_resume')
            elif name == cfg.correction:
                events.request_transition('correction')

        return d.create_key_listener(dispatch, controls_help=(
            '空格=暂停/继续；Tab=开始/结束接管；暂停后 S=成功保存、F=失败保存；Esc=退出'))

    def run_continuous(self, ctx):
        engine, cfg = self._engine, ctx.runtime.cfg
        robot, teleop = ctx.hardware.robot_wrapper, ctx.hardware.teleop
        dataset, events = ctx.data.dataset, self._events
        interpolator, features = self._interpolator, ctx.data.dataset_features
        timer = d.CycleTimer(cfg.fps, interpolator.multiplier)
        task = cfg.dataset.single_task
        target_count = self.config.num_episodes
        saved = 0
        counts = dict(frames=0, intervention_frames=0)
        marker = Path(dataset.root) / 'dagger_recording_mode.json'
        marker.write_text(json.dumps(dict(mode=MODE, paused_frames_recorded=False,
                                        automatic_episode_rotation=False), indent=2) + '\n')
        engine.reset()
        interpolator.reset()
        events.reset()
        engine.resume()
        last_action = None
        correction_tick = 0
        start = time.perf_counter()
        LOG.info('完整任务录制已启动：本次最多新增 %d 段；Tab 不切段。暂停后 S=成功保存，F=失败保存。', target_count)

        def record(obs, action, intervention):
            first_frame = counts['frames'] == 0
            frame = {
                **d.build_dataset_frame(features, obs, prefix=d.OBS_STR),
                **d.build_dataset_frame(features, action, prefix=d.ACTION),
                'task': task,
                'intervention': d.np.array([intervention], dtype=bool),
            }
            dataset.add_frame(frame)
            counts['frames'] += 1
            counts['intervention_frames'] += int(intervention)
            if first_frame:
                LOG.info('开始录制总第 %d 段（已有 %d 段已保存；本次第 %d/%d 段），保存目录：%s',
                         dataset.num_episodes + 1, dataset.num_episodes,
                         saved + 1, target_count, dataset.root)

        reason = 'session_stopped'
        with d.VideoEncodingManager(dataset):
            try:
                while not events.stop_recording.is_set() and not ctx.runtime.shutdown_event.is_set():
                    timer.tick(new_cycle=interpolator.needs_new_action())
                    if cfg.duration > 0 and time.perf_counter() - start >= cfg.duration:
                        reason = 'duration_limit'
                        break
                    transition = events.consume_transition()
                    if transition is not None:
                        old, new = transition
                        self._apply_transition(old, new, engine, interpolator, ctx, last_action, timer)
                        if new == d.DAggerPhase.AUTONOMOUS:
                            last_action = None
                        elif new == d.DAggerPhase.CORRECTING:
                            correction_tick = 0

                    phase = events.phase
                    while not events.attempt_outcomes.empty():
                        outcome = events.attempt_outcomes.get()
                        if phase != d.DAggerPhase.PAUSED:
                            LOG.warning('请先暂停再标记结局：自动执行时按空格，接管时按 Tab，然后按 S 或 F。')
                        elif save_attempt(self, dataset, outcome, 'operator_label', counts):
                            saved += 1
                            timer.log_episode_summary(f'episode {dataset.num_episodes}')
                            timer.restart()
                            LOG.info('累计已保存 %d 段；本次已完成 %d/%d 段。下一段为总第 %d 段。整理好场景后按空格开始，或 Tab 从人工操作开始。',
                                     dataset.num_episodes, saved, target_count, dataset.num_episodes + 1)
                    if saved >= target_count:
                        break
                    if events.upload_requested.is_set():
                        events.upload_requested.clear()
                        if phase == d.DAggerPhase.PAUSED and not dataset.has_pending_frames():
                            self._background_push(dataset, cfg)
                        else:
                            LOG.warning('请先暂停并用 S/F 保存本段，再按 Enter 上传。')

                    with timer.section('observe'):
                        obs = robot.get_observation()
                    if phase == d.DAggerPhase.CORRECTING:
                        with timer.section('process_obs'):
                            processed_obs = ctx.processors.robot_observation_processor(obs)
                        with timer.section('teleop'):
                            action = ctx.processors.teleop_action_processor((teleop.get_action(), obs))
                            command = ctx.processors.robot_action_processor((action, obs))
                        with timer.section('send'):
                            robot.send_action(command)
                        last_action = command
                        self._log_telemetry(processed_obs, action, ctx.runtime)
                        if correction_tick % interpolator.multiplier == 0:
                            with timer.section('record'):
                                record(processed_obs, action, True)
                        correction_tick += 1
                    elif phase == d.DAggerPhase.PAUSED:
                        if last_action:
                            with timer.section('send'):
                                robot.send_action(last_action)
                    else:
                        with timer.section('process_obs'):
                            processed_obs = self._process_observation_and_notify(ctx.processors, obs)
                        if self._handle_warmup(cfg.use_torch_compile, timer):
                            continue
                        action = d.send_next_action(processed_obs, obs, ctx, interpolator, timer)
                        if action is not None:
                            self._log_telemetry(processed_obs, action, ctx.runtime)
                            last_action = ctx.processors.robot_action_processor((action, obs))
                            if interpolator.emitted_policy_action:
                                with timer.section('record'):
                                    record(processed_obs, action, False)
                    timer.wait()
            except BaseException:
                reason = 'exception'
                raise
            finally:
                engine.pause()
                timer.log_run_summary()
                # Preserve interrupted attempts without inventing a task outcome.
                if dataset.has_pending_frames():
                    save_attempt(self, dataset, None, reason, counts)

    d._init_dagger_keyboard = keyboard
    d.DAggerStrategy._run_continuous = run_continuous
