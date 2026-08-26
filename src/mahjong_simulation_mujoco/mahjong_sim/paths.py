"""Centralized project and model paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config" / "mvp.yaml"
MENAGERIE_ROOT = PROJECT_ROOT / "third_party" / "mujoco_menagerie"
FR3_MODEL_PATH = MENAGERIE_ROOT / "franka_fr3" / "fr3.xml"
SHARPA_RIGHT_MODEL_PATH = MENAGERIE_ROOT / "sharpa_wave" / "right_hand.xml"
