.PHONY: install test lint run-api run-dashboard demo-data train

install:
	pip install -r requirements.txt

test:
	python -m pytest tests -q

lint:
	ruff check src app api scripts tests

run-api:
	uvicorn api.main:app --reload

run-dashboard:
	streamlit run app/main.py

demo-data:
	python scripts/generate_demo_data.py

train:
	python scripts/train_model.py
