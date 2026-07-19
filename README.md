# Image-Driven Bot

面向 Huawei Atlas 200I DK A2 的视觉格斗机器人上位机。系统以 YOLOv5、OCR 和二维码解码完成环境感知，再由有限状态机生成有界运动指令，通过串口控制底盘与动作机构。

![实机运行检测帧](docs/images/实机运行检测帧.png)

## 任务流程

```text
寻找柱体 -> 靠近柱体 -> 绕柱寻找标签 -> OCR 解析任务
-> 寻找铜锣 -> 二维码确认目标 -> 精确对准 -> 执行动作
```

控制链路针对摄像头旧帧、检测丢失、二维码反光、麦克纳姆轮漂移和墙边目标等情况设置了稳定等待、有限重试、错误目标排除与安全停止逻辑。

## 目录

| 目录 | 内容 |
|---|---|
| `src/combat_robot` | 感知、运动控制、安全检查与任务状态机 |
| `scripts` | 离线仿真、标定、调试和实机入口 |
| `config` | 相机、串口、任务映射与控制阈值 |
| `tests/offline` | 不连接实机的离线测试 |
| `systemd` | Atlas 板端服务文件 |
| `verification` | 定向仿真与随机压力实验原始结果 |
| `docs` | 架构、标定、实验和串口说明 |

## 环境

- Python 3.8 或兼容版本
- OpenCV、NumPy、pyserial
- 可选：`pyzbar` 与系统 `libzbar`，用于增强二维码解码
- Tesseract OCR 与 `chi_sim` 中文语言包
- Atlas 实机推理需要 CANN、ACL Lite 和对应的 YOLOv5 OM 模型

常规 Python 依赖可以安装为：

```bash
python -m pip install -r requirements.txt
```

训练数据、模型权重、OM/ONNX 文件和运行日志没有收录。请在 `config/system_config.yaml` 中设置本机或开发板上的模型与推理脚本路径。

## 离线验证

PowerShell：

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests/offline -p "test_phase*.py"
python scripts/phase17_visual_simulator.py --quiet
python scripts/phase18_motion_sweep.py --count 120 --seed 42
```

Bash：

```bash
export PYTHONPATH="$PWD/src"
python3 -m unittest discover -s tests/offline -p 'test_phase*.py'
```

模型指标和验证口径见 [实验结果](docs/实验结果.md)。仿真结果用于验证控制逻辑，不等同于实机完成率。

## 板端运行

部署到 `/opt/combat_robot` 后，先完成配置与只读检查：

```bash
cd /opt/combat_robot
export PYTHONPATH="$PWD/src"
python3 scripts/phase11_live_readiness_preflight.py --board
python3 scripts/phase15_combat_live_mission.py --check-config
```

安装启动监听服务：

```bash
bash scripts/install_start_listener_service.sh /opt/combat_robot
systemctl is-enabled combat-robot-start-listener.service
```

实机入口能够发送运动与攻击指令。运行前必须架空底盘或清空场地，确认串口方向、急停方式和下位机固件与 [串口协议](docs/串口协议.md) 一致。
