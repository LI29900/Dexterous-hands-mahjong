# 灵巧手打麻将

单机械臂连接灵巧手完成麻将摸牌、识别、理牌和出牌的仿真与真机 Demo。

## 目录

- `src/`：ROS 2 功能包和机器人运行代码
- `config/`：跨模块共享配置
- `docs/`：设计、接口、标定和演示文档
- `tests/`：系统级测试与仿真回归测试
- `tools/`：数据处理、标定和开发辅助脚本
- `datasets/`：视觉及仿真数据，默认不提交大文件

项目当前已完成 FR3 + Sharpa Wave 右手场景、一筒到九筒虚拟 RGB-D 识别，
以及单牌“抓取—观察—入架—再抓取—牌面朝上弃牌”闭环。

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

从固定观察相机获取 RGB 和深度，不使用 MuJoCo 真值分割，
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

`make cycle` 默认执行两次 RGB-D 观测：首次位姿驱动入架规划，牌架再抓取后的
第二次位姿驱动弃牌和翻牌规划。任一观测失败都不会继续后续动作。

在 MuJoCo 窗口中实时观看，视角会根据牌架取牌和弃牌阶段自动切换：

```bash
make cycle-view
```

可用同样参数在窗口中观看指定牌面的完整循环：

```bash
make cycle-view TILE_CLASS=nine_dots
```
