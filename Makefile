.PHONY: setup check test lint format sim snapshot grasp grasp-view place place-view perceive perceive-initial perceive-all cycle cycle-view autonomous-place benchmark-grasp benchmark-cycle sort-view sorting-snapshot sorting-reset-check

PYTHON := .venv/bin/python
TILE_CLASS ?= three_dots
TRIALS ?= 5
SEED ?= 20260827
START_INDEX ?= 0

setup:
	git submodule update --init --recursive --depth 1
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install --no-build-isolation --no-deps -e .

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check src tests

format:
	$(PYTHON) -m ruff check src tests --fix
	$(PYTHON) -m ruff format src tests

test:
	MUJOCO_GL=egl $(PYTHON) -m pytest

check: lint test
	.venv/bin/mahjong-sim check --duration 3

sim:
	.venv/bin/mahjong-sim view

snapshot:
	MUJOCO_GL=egl .venv/bin/mahjong-sim render

grasp:
	MUJOCO_GL=egl .venv/bin/mahjong-sim grasp

grasp-view:
	MUJOCO_GL=glfw .venv/bin/mahjong-sim grasp-view

place:
	MUJOCO_GL=egl .venv/bin/mahjong-sim place

place-view:
	MUJOCO_GL=glfw .venv/bin/mahjong-sim place-view

perceive:
	MUJOCO_GL=egl .venv/bin/mahjong-sim perceive --tile-class $(TILE_CLASS)

perceive-initial:
	MUJOCO_GL=egl .venv/bin/mahjong-sim perceive-initial

perceive-all:
	MUJOCO_GL=egl .venv/bin/mahjong-sim perceive-all

cycle:
	MUJOCO_GL=egl .venv/bin/mahjong-sim cycle --tile-class $(TILE_CLASS)

cycle-view:
	MUJOCO_GL=glfw .venv/bin/mahjong-sim cycle-view --tile-class $(TILE_CLASS)

autonomous-place:
	MUJOCO_GL=egl .venv/bin/mahjong-sim autonomous-place --tile-class $(TILE_CLASS) --seed $(SEED)

sort-view:
	MUJOCO_GL=glfw .venv/bin/mahjong-sim sort-view --seed $(SEED)

sorting-snapshot:
	MUJOCO_GL=egl .venv/bin/mahjong-sim sorting-snapshot --seed $(SEED)

sorting-reset-check:
	MUJOCO_GL=egl .venv/bin/mahjong-sim sorting-reset-check --trials $(TRIALS) --seed $(SEED)

benchmark-grasp:
	MUJOCO_GL=egl .venv/bin/mahjong-sim benchmark --task grasp --trials $(TRIALS) --seed $(SEED) --start-index $(START_INDEX) --output outputs/grasp-benchmark.json

benchmark-cycle:
	MUJOCO_GL=egl .venv/bin/mahjong-sim benchmark --task cycle --trials $(TRIALS) --seed $(SEED) --start-index $(START_INDEX) --output outputs/cycle-benchmark.json
