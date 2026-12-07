data:   ## Download: Kaggle "Give Me Some Credit" -> data/raw/cs-training.csv
	@echo "kaggle competitions download -c GiveMeSomeCredit -p data/raw && unzip data/raw/*.zip -d data/raw"
train:
	python -m src.train
test:
	python -m pytest -q
api:
	uvicorn api.main:app --reload
ui:
	streamlit run app/streamlit_app.py
docker:
	docker compose up --build
