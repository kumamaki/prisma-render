CXXFLAGS ?= -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic
HEADERS := $(wildcard include/prisma/*.hpp)
EX := examples/berry-pop

.PHONY: all meshes check demo
all: build/berry-pop

build:
	mkdir -p build
build/berry-pop: $(EX)/main.cpp $(EX)/geometry.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@
meshes: | build
	node $(EX)/export.js
build/test: tests/core.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@
build/test-obj: tests/obj.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@
check: build/test build/test-obj build/test-optics
	./build/test-optics
	./build/test-obj
	./build/test
demo: all meshes
	python3 $(EX)/render.py --width 640 --spp 12 0 1

.PHONY: check-demo
check-demo: demo
	python3 tests/check_demo.py

.PHONY: preview
preview:
	node $(EX)/build-preview.mjs

build/knot: examples/knot/main.cpp examples/knot/scene.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-knot
check-knot: build/knot
	python3 tests/check_knot.py

build/atelier: benchmarks/atelier/main.cpp benchmarks/atelier/models.hpp benchmarks/atelier/studio.hpp benchmarks/atelier/number.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

build/test-optics: tests/optics.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-atelier
check-atelier: build/atelier
	python3 tests/check_atelier.py

build/gpu-scene: examples/compute/export.cpp examples/compute/stream.hpp examples/knot/scene.hpp benchmarks/atelier/models.hpp benchmarks/atelier/studio.hpp benchmarks/atelier/number.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

build/test-geometry: tests/geometry.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

build/studio: studio/main.cpp examples/compute/stream.hpp $(wildcard studio/*.hpp) $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-studio
check-studio: build/test-geometry build/studio
	./build/test-geometry
	python3 tests/check_studio.py

.PHONY: check-csg
check-csg: build/studio
	python3 tests/check_csg.py

build/test-photo: tests/photoreal.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-photo
check-photo: build/test-photo build/studio
	./build/test-photo
	python3 tests/check_photo.py

.PHONY: check-portrait benchmark-portrait
build/portrait: examples/portrait/main.cpp examples/portrait/mira.hpp studio/scene.hpp studio/textures.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -Istudio -pthread $< -o $@

build/test-portrait: tests/portrait.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

check-portrait: build/test-portrait build/portrait
	./build/test-portrait
	python3 examples/portrait/render.py --check

benchmark-portrait: build/portrait
	python3 examples/portrait/render.py --benchmark

build/test-contracts: tests/contracts.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-contracts
check-contracts: build/test-contracts
	./build/test-contracts
	python3 tests/check_contracts.py

# === scene-accel ===
build/test-accel: tests/accel.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

build/bench-instancing: benchmarks/accel/instancing_bench.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-accel
check-accel: build/test-accel build/bench-instancing
	./build/test-accel
# === /scene-accel ===

# === assets-gltf ===
build/test-wire-scene: tests/wire_scene.cpp include/prisma/wire_scene.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-assets
check-assets: build/test-wire-scene
	python3 tests/check_assets_gltf.py
# === /assets-gltf ===

# === physical-transport ===
build/test-openpbr: tests/openpbr.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-openpbr
check-openpbr: build/test-openpbr
	python3 tests/check_openpbr.py
# === /physical-transport ===

# === webgpu-runtime ===
.PHONY: check-webgpu-runtime
check-webgpu-runtime:
	python3 tests/check_webgpu_runtime.py
# === /webgpu-runtime ===

# === film-reconstruction ===
build/test-film: tests/film_reconstruct.cpp include/prisma/exr.hpp include/prisma/reconstruct.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

build/bench-temporal: benchmarks/film/temporal_bench.cpp include/prisma/reconstruct.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-film
check-film: build/test-film build/bench-temporal
	./build/test-film
	python3 tests/check_film.py
# === /film-reconstruction ===

# === geometry-animation ===
build/test-geoanim: tests/geoanim.cpp include/prisma/curves.hpp include/prisma/deform.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

build/bench-geoanim: benchmarks/geoanim/geoanim_bench.cpp include/prisma/curves.hpp include/prisma/deform.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-geoanim
check-geoanim: build/test-geoanim build/bench-geoanim
	python3 tests/check_geoanim.py
# === /geometry-animation ===

# === studio-interactive ===
.PHONY: check-editor
check-editor: build/studio
	python3 tests/check_editor.py
# === /studio-interactive ===

# === product ===
build/test-product: tests/product.cpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -Iinclude -pthread $< -o $@

.PHONY: check-product
check-product: build/test-product
	./build/test-product
# === /product ===
