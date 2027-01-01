"""Small calibrated-endpoint tolerance, never whole-turn wrapping."""

import logging


def bounded_start_position(arm, name, raw, label='', tolerance=2.0):
    c = arm.bus.calibration[name]
    bounded = max(c.range_min, min(c.range_max, raw))
    if bounded == raw:
        return raw
    motor = arm.bus.motors[name]
    mode = motor.norm_mode.name
    if mode == 'DEGREES':
        resolution = arm.bus.model_resolution_table[motor.model] - 1
        difference = abs(raw - bounded) * 360 / resolution
        unit = '°'
    elif mode in ('RANGE_0_100', 'RANGE_M100_100'):
        scale = 100 if mode == 'RANGE_0_100' else 200
        difference = abs(raw - bounded) * scale / (c.range_max - c.range_min)
        unit = '归一化单位'
    else:
        raise RuntimeError(f'{label}_{name}: 不支持的起始位置单位 {mode}')
    if difference > tolerance:
        raise RuntimeError(
            f'{label}_{name} 起始位置越界：raw={raw}, 范围={c.range_min}..{c.range_max}，'
            f'超出 {difference:.3f}{unit}，超过 {tolerance}{unit} 容差；拒绝开启扭矩'
        )
    logging.getLogger(__name__).warning(
        '主臂起始边界容差：%s_%s raw=%d，开启时目标收回到 %d（调整 %.3f%s）；不执行整圈取模',
        label, name, raw, bounded, difference, unit)
    return bounded
