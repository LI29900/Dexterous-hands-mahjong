# 灵巧手打麻将

单机械臂连接灵巧手完成麻将摸牌、识别、理牌和出牌的仿真与真机 Demo。

## 目录

- `src/`：ROS 2 功能包和机器人运行代码
- `config/`：跨模块共享配置
- `docs/`：设计、接口、标定和演示文档
- `tests/`：系统级测试与仿真回归测试
- `tools/`：数据处理、标定和开发辅助脚本
- `datasets/`：视觉及仿真数据，默认不提交大文件

项目当前已完成 FR3 + Sharpa Wave 右手场景、固定 RGB-D 相机引导首抓、
一筒到九筒牌面识别，以及单牌“抓取—观察—入架—再抓取—牌面朝上弃牌”闭环。

当前第一版配置为 Franka Research 3 + Sharpa Wave 右手，需求基线见
`docs/mvp_requirements.md`，机器可读参数见 `config/mvp.yaml`。

## 快速开始

```bash
git submodule update --init --recursive --depth 1
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/mahjong-sim check
```

交互式查看场景：

```bash
.venv/bin/mahjong-sim view
```

生成无需窗口的场景快照：

```bash
make snapshot
```

运行拇指—食指单牌捏取与抬升：

```bash
make grasp
```

该命令默认先由固定外部 RGB-D 相机估计初始牌位置和偏航角，再生成首抓轨迹。

在交互式 MuJoCo 窗口实时观看完整抓取过程：

```bash
make grasp-view
```

运行抓取、移动到观察位、放入牌架和撤离的完整闭环：

```bash
make place
```

在 MuJoCo 窗口中以真实时间观看完整闭环：

```bash
make place-view
```

窗口会先用全局视角播放，完成后自动切换到牌架特写。

单独检查首抓前的固定相机定位：

```bash
make perceive-initial
```

标注结果写入 `outputs/initial-perception.png`。从手持观察相机获取 RGB 和深度，不使用 MuJoCo 真值分割，
识别三筒并估计 6D 位姿：

```bash
make perceive
```

标注结果写入 `outputs/perception.png`。

选择其他筒子牌，或一次回归全部九种牌面：

```bash
make perceive TILE_CLASS=seven_dots
make perceive-all
```

九宫格结果写入 `outputs/circle-suit-perception.png`。

运行“摸牌—观察—入架—再抓取—牌面朝上弃牌”完整循环：

```bash
make cycle
```

`make cycle` 默认执行三次 RGB-D 观测：固定相机位姿驱动首抓；抓起后的首次手持位姿
驱动入架；牌架再抓取后的第二次手持位姿驱动弃牌和翻牌。任一必要观测失败都不会继续
不安全的后续动作。

在 MuJoCo 窗口中实时观看，视角会根据牌架取牌和弃牌阶段自动切换：

```bash
make cycle-view
```

可用同样参数在窗口中观看指定牌面的完整循环：

```bash
make cycle-view TILE_CLASS=nine_dots
```

运行工作区自主摸牌与入架（起始位置和偏航由 seed 随机生成）：

```bash
make autonomous-place SEED=20260828 TILE_CLASS=three_dots
```

该模式在 160 mm × 240 mm 安全工作区内通过多视角 RGB-D 选择、在线 IK 和双指
接触反馈生成动作，模拟器初始真值不传给策略。详细边界和指定位姿命令见
`docs/autonomous_pick_place.md`。

查看新一代无牌架理牌任务的 13 张背面朝上随机初始场景：

```bash
make sort-view SEED=20260828
```

生成同一随机种子的离屏快照，或压力测试任务重置器：

```bash
make sorting-snapshot SEED=20260828
make sorting-reset-check TRIALS=10000 SEED=20260828
```

该场景独立于旧单牌 Demo：蓝色边界为随机摸牌区，黄色方格是无物理夹具的虚拟暂存位，
红色细带是最终紧密牌列。当前实现状态和验收定义见 `docs/thirteen_tile_sorting.md`。

运行可复现的随机化抓取或完整循环评估：

```bash
make benchmark-grasp TRIALS=5 SEED=20260827
make benchmark-cycle TRIALS=5 SEED=20260827
```

随机范围覆盖质量 7.5–9 g、初始位置 ±5 mm、偏航 ±10°、滑动摩擦 0.55–0.75、
控制延迟 0–20 ms，以及相机位置 ±1 mm、相机姿态 ±0.25°、RGB 噪声 0–3、深度噪声
0–0.5 mm 和 FR3 控制增益 0.90–1.10。JSON 报告写入 `outputs/grasp-benchmark.json`
或 `outputs/cycle-benchmark.json`；完整 100 次验收方法见 `docs/randomized_benchmark.md`。

当前正式仿真基线为：seed `20260831` 下视觉引导抓取 100/100（`80ba942`），完整单牌
循环 100/100（`a480d17`），Wilson 95% 下界均为 96.30%。完整结果、失败样本修复和复现
方法见 `docs/benchmarks/2026-08-27-sim-to-real-randomization.md`。

当前仍处于全仿真阶段；进入真机前所需的接口、安装、相机和安全数据见
`docs/pre_hardware_checklist.md`。
