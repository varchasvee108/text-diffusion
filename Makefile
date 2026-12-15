.PHONY: install data train train-small train-masked train-text infer test

CONFIG ?= config/config.toml

install:
	pip install -e ".[dev]"

data:
	python -m scripts.prepare_data --config $(CONFIG)

train:
	python -m scripts.train --config $(CONFIG)

train-small:
	python -m scripts.train --config config/small.toml

train-masked:
	python -m scripts.train --config config/masked.toml

train-text:
	python -m scripts.train --config config/text.toml

infer:
	python -m scripts.infer --config $(CONFIG)

test:
	pytest -q tests
