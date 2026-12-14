.PHONY: install test train serve
install:
	pip install -r requirements.txt
test:
	pytest -q
train:           ## download data, compare models on clean and disguised scams, save the final model
	PYTHONPATH=src python scripts/train.py --config configs/default.yaml --out results --artifacts artifacts
serve:           ## web page at http://localhost:8003, API at POST /check
	uvicorn scamshield.api:app --app-dir src --port 8003
