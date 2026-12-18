.PHONY: help build test test-cpp test-py lint bench verify clean

help:
	@echo "Targets: build, test, test-cpp, test-py, lint, bench, verify, clean"

build:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
		-DPRISM_BUILD_PYBIND11=ON -DPRISM_BUILD_BENCHMARKS=ON \
		-Dpybind11_DIR=$$(python -m pybind11 --cmakedir)
	cmake --build build --parallel 4

test: test-cpp test-py

test-cpp:
	cmake --build build --target prism_core_tests
	ctest --test-dir build --output-on-failure

test-py:
	python -m pytest -q

lint:
	pre-commit run --all-files

bench:
	python benchmarks/bench_ops.py

verify:
	python -m prism.cli verify

clean:
	rm -rf build .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
