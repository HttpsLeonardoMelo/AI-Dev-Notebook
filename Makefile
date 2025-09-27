.PHONY: help setup kernel run clean

help:
	@echo "Targets:"
	@echo "  setup   - create venv and install requirements"
	@echo "  kernel  - register Jupyter kernel"
	@echo "  run     - launch Jupyter Lab"
	@echo "  clean   - remove __pycache__ and build artifacts"

setup:
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

kernel:
	. .venv/bin/activate && python -m ipykernel install --user --name ai-dev-notebook --display-name "AI Dev Notebook"

run:
	. .venv/bin/activate && jupyter lab

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
