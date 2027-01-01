"""SO-101 DAgger handover: prime goals before torque and verify writes."""

import logging
import math
import os
import threading
import time

from leader_start_bounds import bounded_start_position


def bounded_handover_target(teleop, target_pos, robot=None, margin=1.0, max_adjustment=5.0):
    """Intersect calibrated ranges in joint units; reject large discrepancies."""
    target = dict(target_pos)
    log = logging.getLogger(__name__)
    for side in ('left', 'right'):
        leader = getattr(teleop, side + '_arm')
        follower = getattr(robot, side + '_arm') if robot is not None else None
        for name, motor in leader.bus.motors.items():
            key = f'{side}_{name}.pos'
            if key not in target:
                continue
            value = float(target[key])
            if not math.isfinite(value):
                raise RuntimeError(f'交接目标不是有限数值：{key}={value}')
            ranges = []
            for arm in (leader, follower):
                if arm is None:
                    continue
                c = arm.bus.calibration[name]
                id_ = arm.bus.motors[name].id
                ends = [arm.bus._normalize({id_: raw})[id_]
                        for raw in (c.range_min, c.range_max)]
                ranges.append((min(ends), max(ends)))
            low = max(r[0] for r in ranges) + margin
            high = min(r[1] for r in ranges) - margin
            if low > high:
                raise RuntimeError(f'主从臂没有可用的共同交接范围：{key}')
            bounded = max(low, min(high, value))
            if abs(bounded - value) > max_adjustment:
                raise RuntimeError(f'交接目标偏离合法范围过大：{key}={value:.3f}，安全目标={bounded:.3f}')
            raw = leader.bus._unnormalize({motor.id: bounded})[motor.id]
            c = leader.bus.calibration[name]
            if not c.range_min <= raw <= c.range_max:
                raise RuntimeError(f'交接目标换算越界：{key}, raw={raw}')
            target[key] = bounded
            if abs(bounded - value) > 1e-6:
                log.warning('交接目标调整：%s 原目标=%.3f 安全目标=%.3f 调整量=%.3f（度/夹爪百分比）',
                            key, value, bounded, bounded - value)
    return target


def install():
    import lerobot.rollout.strategies.dagger as dagger
    from lerobot.teleoperators.so_leader import SOLeader

    original_transition = dagger.DAggerStrategy._apply_transition
    original_run = dagger.DAggerStrategy.run
    log = logging.getLogger(__name__)

    def configure_leader_without_mode_reset(self):
        # Keep an existing position-mode reference intact. Mode changes belong
        # to explicit recovery/calibration, not every ordinary DAgger startup.
        self.bus.disable_torque()
        for name in self.bus.motors:
            mode = self.bus.read('Operating_Mode', name, normalize=False, num_retry=2)
            if mode != 0:
                raise RuntimeError(f'主臂 {name} 不在位置模式，停止连接，禁止自动重置坐标')
        self.bus.configure_motors()
        log.info('主臂连接保留现有位置模式，不重复写入 Operating_Mode。')

    SOLeader.configure = configure_leader_without_mode_reset

    def torque(teleop, enabled):
        errors = []
        for side in ('left', 'right'):
            arm = getattr(teleop, side + '_arm')
            try:
                arm.bus.sync_write('Torque_Enable', {m: int(enabled) for m in arm.bus.motors})
                arm.bus.sync_write('Lock', {m: int(enabled) for m in arm.bus.motors})
                values = {m: arm.bus.read('Torque_Enable', m, num_retry=2) for m in arm.bus.motors}
                if any(v != int(enabled) for v in values.values()):
                    raise RuntimeError(f'{side} 主臂扭矩确认失败：{values}')
            except Exception as exc:
                if enabled:
                    raise
                errors.append(f'{side}: {exc}')
        if errors:
            raise RuntimeError('主臂关闭扭矩未能全部确认：' + '; '.join(errors))

    def prime_current(teleop):
        start = {}
        snapshots = []
        for side in ('left', 'right'):
            arm = getattr(teleop, side + '_arm')
            raw = {m: arm.bus.read('Present_Position', m, normalize=False, num_retry=2)
                   for m in arm.bus.motors}
            raw = {m: bounded_start_position(arm, m, value, side) for m, value in raw.items()}
            snapshots.append((side, arm, raw))
        # Validate both arms before writing either arm's goal.
        for side, arm, raw in snapshots:
            arm.bus.sync_write('Goal_Position', raw, normalize=False)
            normalized = arm.bus._normalize({arm.bus.motors[m].id: v for m, v in raw.items()})
            start.update({f'{side}_{m}.pos': normalized[arm.bus.motors[m].id] for m in raw})
            log.info('主臂开启扭矩前已同步起始目标（最多2度边界修正）：%s %s', side, raw)
        return start

    def enable(teleop):
        try:
            start = prime_current(teleop)
            torque(teleop, True)
            return start
        except BaseException:
            torque(teleop, False)
            raise

    def move(teleop, target_pos, duration_s=2.0, fps=30):
        target = bounded_handover_target(teleop, target_pos, getattr(teleop, '_dagger_handover_robot', None))
        steps = max(1, int(duration_s * fps))
        try:
            start = enable(teleop)
            for i in range(steps + 1):
                if i % 6 == 0:
                    for side in ('left', 'right'):
                        arm = getattr(teleop, side + '_arm')
                        for m in arm.bus.motors:
                            if arm.bus.read('Status', m, normalize=False, num_retry=2):
                                raise RuntimeError(f'交接期间电机故障：{side}_{m}')
                t = i / steps
                teleop.send_feedback({k: (1-t)*v + t*target.get(k, v) for k, v in start.items()})
                time.sleep(1/fps)
            measured = teleop.get_action()
            for side in ('left', 'right'):
                key = f'{side}_shoulder_lift.pos'
                log.info('肩抬升交接反馈：%s 目标=%.2f° 实际=%.2f° 误差=%.2f°', side,
                         target[key], measured[key], abs(target[key]-measured[key]))
                if abs(target[key]-measured[key]) > 10:
                    raise RuntimeError(f'{side} 主臂肩抬升未到位，误差超过10度')
        except BaseException:
            torque(teleop, False)
            raise

    def transition(self, old_phase, new_phase, engine, interpolator, ctx, prev_action, timer=None):
        teleop = ctx.hardware.teleop
        teleop._dagger_handover_robot = ctx.hardware.robot_wrapper.inner
        # Scope these verified operations to this DAgger teleoperator instance.
        teleop.enable_torque = lambda: enable(teleop)
        teleop.disable_torque = lambda: torque(teleop, False)
        result = original_transition(self, old_phase, new_phase, engine, interpolator, ctx, prev_action, timer)
        if (os.environ.get('DAGGER_START_CORRECTION') == '1'
                and old_phase == dagger.DAggerPhase.AUTONOMOUS
                and new_phase == dagger.DAggerPhase.PAUSED):
            self._events.request_transition('correction')
        return result

    def run(self, ctx):
        # Context is fully initialized here; failed preflight/model/context setup
        # must never replace the user's last usable collection pointer.
        pointer = os.environ.get('DAGGER_CURRENT_DATASET_FILE')
        if pointer:
            from pathlib import Path
            root = Path(ctx.data.dataset.root).resolve()
            expected = Path(os.environ['DAGGER_EXPECTED_DATASET_ROOT']).resolve()
            if root != expected or not (root / 'meta' / 'info.json').is_file():
                raise RuntimeError('数据集初始化路径未确认，拒绝更新续录指针')
            target = Path(pointer)
            temporary = target.with_name(target.name + f'.{os.getpid()}.tmp')
            temporary.write_text(str(root) + '\n', encoding='utf-8')
            os.replace(temporary, target)
        done = threading.Event()
        if os.environ.get('DAGGER_START_CORRECTION') == '1':
            def pause_for_takeover():
                if not done.wait(3):
                    self._events.request_transition('pause_resume')
            threading.Thread(target=pause_for_takeover, daemon=True).start()
        try:
            return original_run(self, ctx)
        finally:
            done.set()

    dagger.teleop_smooth_move_to = move
    dagger.DAggerStrategy._apply_transition = transition
    dagger.DAggerStrategy.run = run
