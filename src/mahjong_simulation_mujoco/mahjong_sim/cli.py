"""Command-line entry points for checking and running the simulation."""

import argparse
import sys
import time

import mujoco
import numpy as np

from mahjong_sim.scene import build_scene


def _model_summary(model: mujoco.MjModel) -> str:
    return "\n".join(
        (
            f"model: {model.names[: model.nnames].split(bytes([0]), 1)[0].decode()}",
            f"bodies: {model.nbody}",
            f"joints: {model.njnt}",
            f"position coordinates (nq): {model.nq}",
            f"actuators: {model.nu}",
            f"geometries: {model.ngeom}",
            f"cameras: {model.ncam}",
        )
    )


def check_scene(duration: float) -> int:
    """Compile the model, simulate briefly, and report numerical health."""

    scene = build_scene()
    steps = max(1, round(duration / scene.model.opt.timestep))
    for _ in range(steps):
        mujoco.mj_step(scene.model, scene.data)

    state_is_finite = bool(
        np.all(np.isfinite(scene.data.qpos)) and np.all(np.isfinite(scene.data.qvel))
    )
    tile_body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
    tile_height = float(scene.data.xpos[tile_body_id, 2])

    print(_model_summary(scene.model))
    print(f"simulated_seconds: {scene.data.time:.3f}")
    print(f"state_finite: {state_is_finite}")
    print(f"tile_center_height_m: {tile_height:.5f}")
    return 0 if state_is_finite and tile_height > 0 else 1


def launch_viewer() -> int:
    """Launch the interactive MuJoCo viewer."""

    from mujoco import viewer

    scene = build_scene()
    with viewer.launch_passive(scene.model, scene.data) as window:
        while window.is_running():
            step_start = time.monotonic()
            mujoco.mj_step(scene.model, scene.data)
            window.sync()
            remaining = scene.model.opt.timestep - (time.monotonic() - step_start)
            if remaining > 0:
                time.sleep(remaining)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FR3 + Sharpa Wave mahjong simulation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="compile and run a headless smoke test")
    check.add_argument("--duration", type=float, default=1.0, help="simulation seconds")
    subparsers.add_parser("view", help="launch the interactive MuJoCo viewer")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check":
        if args.duration <= 0:
            raise SystemExit("--duration must be positive")
        return check_scene(args.duration)
    if args.command == "view":
        return launch_viewer()
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
