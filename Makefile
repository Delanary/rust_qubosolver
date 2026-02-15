CARGO := PATH="/Users/frybochkin/.cargo/bin:$(PATH)" cargo

.PHONY: install clean sync update reinstall dev bench asm-matvec asm-spmv asm-update asm-step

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
dev:
	uv run maturin develop --release

bench:
	$(CARGO) build --release --bin bench_hwc --no-default-features
	./target/release/bench_hwc 800 10000

# ---------- assembly inspection ----------
asm-matvec:
	$(CARGO) asm --release --no-default-features --bin bench_hwc "matvec_f32_sgemm"

asm-sgemv:
	$(CARGO) asm --release --no-default-features --bin bench_hwc "matvec_f32_sgemv"

asm-simd:
	$(CARGO) asm --release --no-default-features --bin bench_hwc "matvec_f32_simd"

asm-spmv:
	$(CARGO) asm --release --no-default-features --bin bench_hwc "spmv_neon"

asm-update:
	$(CARGO) asm --release --no-default-features --bin bench_hwc "update_bsb_neon"
