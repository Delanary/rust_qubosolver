CARGO := PATH="/Users/frybochkin/.cargo/bin:$(PATH)" cargo

.PHONY: install clean sync update reinstall build dev microbench sb_bench sb_sweep bench

# ---------- uv / python ----------
install:
	uv sync

clean:
	rm -rf .venv

sync:
	uv sync

update:
	uv lock --upgrade
	uv sync

reinstall: clean install

# ---------- rust build ----------
build:
	$(CARGO) build --release --no-default-features

dev:
	uv run maturin develop --release

# ---------- benchmarks ----------
microbench:
	$(CARGO) run --release --no-default-features --bin microbench

sb_bench:
	$(CARGO) run --release --no-default-features --bin sb_bench

sb_sweep:
	$(CARGO) run --release --no-default-features --bin sb_sweep -- $(ARGS)

bench: dev
	uv run python -m bench
