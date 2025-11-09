.PHONY: install dev lint test docker clean
install: ; pip install -e .
dev: ; pip install -e ".[dev]"
lint: ; ruff check src tests
test: ; pytest --cov=tools_router --cov-report=term-missing
docker: ; docker build -t tools-router:latest .
clean: ; rm -rf build dist *.egg-info .pytest_cache .ruff_cache
