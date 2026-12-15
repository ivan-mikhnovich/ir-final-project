.DEFAULT_GOAL := jupyter

UV ?= uv
DATA ?= data
WORKERS ?= 8
DEVICE ?= cuda:0
TRAIN_STEPS ?= 1000
MAGNUM_MODEL ?= lexical-model.json
MAGNUM_SUBMISSION ?= data/submission-magnum.csv
BOOST_MODEL ?= models/boost
BOOST_TRAIN_MODEL ?= data/models/boost-trained
BOOST_SUBMISSION ?= data/submission-boost.csv
QWEN_MODEL ?= models/qwen3-reranker-0.6b-step1000
QWEN_TRAIN_MODEL ?= data/models/qwen-trained
QWEN_SUBMISSION ?= data/submission-qwen.csv

.PHONY: jupyter venv register-kernel unregister-kernel clean
.PHONY: help sync sync-boost sync-qwen train-magnum predict-magnum train-boost predict-boost train-qwen predict-qwen requirements

jupyter: register-kernel
	.venv-notebook/bin/jupyter-lab --ServerApp.root_dir=. \
	  --ServerApp.jpserver_extensions=notebook=False --LabApp.extension_manager=readonly \
	  notebook/notebook.ipynb $(JUPYTER_ARGS)

venv:
	UV_PROJECT_ENVIRONMENT=.venv-notebook $(UV) sync --locked --no-default-groups --group notebook

register-kernel: venv
	.venv-notebook/bin/python -m ipykernel install --sys-prefix --name vk-marco --display-name "VK MARCO (Python 3.12)"

unregister-kernel:
	rm -rf -- .venv-notebook/share/jupyter/kernels/vk-marco

clean:
	rm -rf -- .venv-notebook

help:
	@printf '%s\n' 'jupyter (default)          Open the executed notebook in JupyterLab.' \
	  'venv / register-kernel / unregister-kernel    Manage the local notebook environment and kernel.' \
	  'clean                      Remove only .venv-notebook.' \
	  'sync / sync-boost / sync-qwen     Install locked dependencies for one method.' \
	  'train-magnum / train-boost / train-qwen       Train and save a ranker.' \
	  'predict-magnum / predict-boost / predict-qwen Write a submission CSV; never upload it.' \
	  'requirements               Export the complete locked runtime for pip.'

sync:
	$(UV) sync --locked --no-default-groups

sync-boost:
	$(UV) sync --locked --no-default-groups --group boost

sync-qwen:
	$(UV) sync --locked --no-default-groups --group qwen

train-magnum:
	$(UV) run --locked solution.py --method=magnum --train --model_file="$(MAGNUM_MODEL)" --workers="$(WORKERS)" "$(DATA)"

predict-magnum:
	$(UV) run --locked solution.py --method=magnum --model_file="$(MAGNUM_MODEL)" --submission_file="$(MAGNUM_SUBMISSION)" --workers="$(WORKERS)" "$(DATA)"

train-boost:
	$(UV) run --locked --group boost solution.py --method=boost --train --model_file="$(BOOST_TRAIN_MODEL)" --workers="$(WORKERS)" "$(DATA)"

predict-boost:
	$(UV) run --locked --group boost solution.py --method=boost --model_file="$(BOOST_MODEL)" --submission_file="$(BOOST_SUBMISSION)" --workers="$(WORKERS)" "$(DATA)"

train-qwen:
	$(UV) run --locked --group qwen solution.py --method=qwen --train --model_file="$(QWEN_TRAIN_MODEL)" --device="$(DEVICE)" --train_steps="$(TRAIN_STEPS)" "$(DATA)"

predict-qwen:
	$(UV) run --locked --group qwen solution.py --method=qwen --model_file="$(QWEN_MODEL)" --submission_file="$(QWEN_SUBMISSION)" --device="$(DEVICE)" "$(DATA)"

requirements:
	$(UV) export --locked --no-default-groups --group boost --group qwen --no-emit-project --emit-index-url --no-hashes > requirements.txt.tmp && mv requirements.txt.tmp requirements.txt
