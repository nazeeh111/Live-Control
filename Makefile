CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic
PYTHON ?= python3

.PHONY: all test replay
all: build/live.so

build/live.so: src/api.cpp $(wildcard src/*.hpp)
	mkdir -p build
	$(CXX) $(CXXFLAGS) -shared -fPIC -o $@ $<

test: build/live.so
	$(PYTHON) -m unittest discover -s tests -v

replay: build/live.so
	$(PYTHON) replay.py
