"""DAgger entry point with Chinese prompts and verified SO-101 handover."""

import logging
import os
import re


def chinese_message(message: str) -> str:
    if os.environ.get('DAGGER_FULL_EPISODES') == '1':
        if message == 'Entering correction mode - human teleop control':
            return '人工接管已开始，继续录入当前任务；Tab 结束接管但不保存或切段。'
        if message == 'Pausing engine - robot holds position':
            return '模型已暂停。Tab 接管；空格继续；S 成功保存整段；F 失败保存整段。'
        if message.startswith('Using terminal keyboard input'):
            return '保持本终端获得焦点：空格暂停/继续，Tab 开始/结束接管，暂停后 S/F 成功/失败保存整段，Esc 退出。'
    exact = {
        'Stop recording...': '正在停止采集……',
        'Stopping DAgger recording': '正在停止 DAgger 采集',
        'Stopping keyboard listener': '正在关闭键盘监听',
        'Finalizing dataset...': '正在完成数据写入，请勿关闭终端……',
        'Final in-progress episode saved': '退出前的未完成片段已保存',
        'DAgger strategy teardown complete': 'DAgger 采集已退出',
        'Pausing engine - robot holds position': '已暂停模型，机械臂保持当前位置。按 Tab 开始人工接管；按空格继续模型。',
        'Entering correction mode - human teleop control': '人工接管录制已开始：使用主臂控制；再次按 Tab 结束并保存本段。',
        'Smooth handover: moving leader arm to follower position': '正在平滑交接：主臂对齐从臂位置。',
        'Smooth handover: sliding follower to teleop position': '正在平滑交接：从臂对齐主臂位置。',
        'Resuming autonomous mode - resetting engine and interpolator': '模型自动执行已恢复。按空格暂停，暂停后按 Tab 接管。',
        'Upload requested by user': '已请求上传数据集到 Hugging Face。',
        'DAgger corrections-only loop ended — pausing engine': '人工纠正采集结束，正在暂停推理。',
        'DAgger continuous control loop ended — pausing engine': '连续采集结束，正在暂停推理。',
        'Shutting down push executor (waiting for pending pushes)...': '正在等待后台上传任务结束……',
        'Dataset uploaded to hub': '数据集已上传到 Hugging Face。',
    }
    if message in exact:
        return exact[message]
    if message.startswith('Using terminal keyboard input'):
        return '键盘控制已启用，请保持本终端获得焦点：空格=暂停/继续；Tab=开始/结束接管；Enter=上传；Esc=停止。'
    match = re.fullmatch(r'Correction (\d+)/(\d+) saved', message)
    if match:
        return f'本次第 {match[1]} 段人工纠正已保存（本次目标 {match[2]} 段）。按空格继续模型，或按 Tab 录下一段。'
    match = re.fullmatch(r'Phase transition: (\S+) -> (\S+)', message)
    if match:
        labels = {'autonomous': '模型自动执行', 'paused': '暂停保持', 'correcting': '人工接管录制'}
        return '状态切换：' + labels.get(match[1].lower(), match[1]) + ' → ' + labels.get(match[2].lower(), match[2])
    match = re.fullmatch(r'DAgger corrections-only recording started \(target: (\d+) episodes\)', message)
    if match:
        return f'DAgger 已启动：本次最多新增 {match[1]} 段，只保存人工接管片段；当前模型正在自动执行。'
    if message.startswith('DAgger strategy ready '):
        return 'DAgger 初始化完成。空格暂停模型，Tab 开始/结束人工接管，Esc 停止采集。'
    return message


def install_chinese_logging() -> None:
    original = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = original(*args, **kwargs)
        translated = chinese_message(record.getMessage())
        if translated != record.getMessage():
            record.msg, record.args = translated, ()
        return record

    logging.setLogRecordFactory(factory)


if __name__ == '__main__':
    install_chinese_logging()
    from dagger_safe_handover import install as install_safe_handover

    install_safe_handover()
    if os.environ.get('DAGGER_FULL_EPISODES') == '1':
        from dagger_full_episodes import install as install_full_episodes

        install_full_episodes()
    if os.environ.get('DAGGER_DIAGNOSTIC_LOG'):
        from dagger_handover_diagnostic import install

        install(os.environ['DAGGER_DIAGNOSTIC_LOG'])
    from lerobot.scripts.lerobot_rollout import main

    main()
