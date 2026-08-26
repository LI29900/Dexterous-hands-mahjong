# 开发环境

## 当前主机

- CPU：Intel Core i5-13500HX，20 逻辑线程
- 内存：16 GB
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU
- Python：3.13
- MuJoCo：项目固定为 3.11.0
- GPU 驱动状态：硬件和内核模块可见，EGL 离屏渲染已验证；`nvidia-smi` 当前无法连接驱动

MuJoCo 的动力学和无界面回归测试先使用 CPU。GPU 驱动问题不阻塞模型加载、控制逻辑和
物理测试；启用交互式 GPU 渲染前需要单独排查。

## 初始化

```bash
git submodule update --init --recursive --depth 1
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
```

## 质量检查

```bash
MUJOCO_GL=egl .venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

测试套件包含 MuJoCo RGB-D 离屏渲染，因此在当前 NVIDIA 主机上使用 EGL。

也可以使用统一入口：

```bash
make setup
make check
make sim
```
