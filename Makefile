# ==============================================================================
# Makefile for Akshar Devanagari IME
# Universal Phonetic Input Method Engine for the Devanagari Script
# ==============================================================================

# --- Variables ---
RUST_LIB_NAME := libakshar_ime.so
C_ENGINE_NAME := devanagari-smart
TARGET_DIR    := target/release

# Compiler and Linker Flags (discovered via pkg-config for portability)
CFLAGS   := $(shell pkg-config --cflags ibus-1.0 jansson 2>/dev/null) -fPIC -O2
LDFLAGS  := $(shell pkg-config --libs ibus-1.0 jansson 2>/dev/null)

# System Installation Paths
PREFIX             ?= /usr
LIB_DIR            := $(PREFIX)/lib
IBUS_ENGINE_DIR    := $(PREFIX)/lib/ibus/engines
IBUS_COMPONENT_DIR := $(PREFIX)/share/ibus/component
DATA_DIR           := $(PREFIX)/share/akshar-ime

# Privilege management: drop privileges to SUDO_USER for cargo, elevate for install
SUDO        := $(if $(filter 0,$(shell id -u)),,sudo)
RUN_AS_USER := $(if $(and $(filter 0,$(shell id -u)),$(SUDO_USER)),sudo -u $(SUDO_USER),)

# Trigram pruning threshold for fitting size budget (12-15MB container budget; E2 showed 1e-4 preserves 99.7% trigrams)
DESKTOP_TRIGRAM_THRESHOLD ?= 1e-4

.PHONY: all release debug test check check-native check-wasm \
        install uninstall reinstall restart-ibus \
        data-prepare lexicon train calibrate promote model eval eval-session \
        eval-stratified eval-interactive \
        wasm wasm-clean clean reset-learning release-upload release-checksums help

# --- Build Targets ---

all: release  ## Build the Rust library and C engine for release (default).

release: rust_lib c_engine  ## Build release library and C IBus binary.

debug:  ## Build the Rust library in debug mode.
	@echo "Building Rust library in debug mode..."
	@cargo build

test:  ## Run Rust tests and regression suites.
	@echo "Running tests..."
	@cargo test --release

rust_lib:
	@echo "Building Rust library in release mode..."
	@$(RUN_AS_USER) cargo build --release

c_engine: rust_lib
	@echo "Building C engine against release library..."
	@$(RUN_AS_USER) $(CC) $(CFLAGS) -o $(TARGET_DIR)/$(C_ENGINE_NAME) src/ibus_engine.c \
		-L$(TARGET_DIR) -lakshar_ime $(LDFLAGS) -Wl,-rpath,$(LIB_DIR)

# --- Quality & Lint Checks ---

check: check-native check-wasm  ## Run formatting check, clippy, tests, and wasm compile check.
	@echo "All checks passed successfully."

check-native:  ## Check formatting, run clippy with warnings denied, and execute test suite.
	@echo "==> cargo fmt --check"
	@cargo fmt --check || { echo "Run 'cargo fmt' to fix formatting."; exit 1; }
	@echo "==> cargo clippy -D warnings"
	@cargo clippy --release --all-targets -- -D warnings
	@echo "==> cargo test"
	@cargo test --release

check-wasm:  ## Check compilation and clippy for the wasm32 target.
	@if ! rustup target list --installed 2>/dev/null | grep -q wasm32-unknown-unknown; then \
		echo "==> wasm32-unknown-unknown not installed; skipping (run: rustup target add wasm32-unknown-unknown)"; \
		exit 0; \
	fi
	@echo "==> cargo check (wasm32)"
	@cargo check --features wasm --target wasm32-unknown-unknown
	@echo "==> cargo clippy (wasm32) -D warnings"
	@cargo clippy --features wasm --target wasm32-unknown-unknown -- -D warnings

# --- IBus Installation ---

install: release  ## Install engine and unified Devanagari model to system directories.
	@echo "Installing Akshar Devanagari IME..."
	@$(SUDO) mkdir -p $(IBUS_ENGINE_DIR) $(IBUS_COMPONENT_DIR) $(DATA_DIR)
	@$(SUDO) install -m 755 $(TARGET_DIR)/$(C_ENGINE_NAME) $(IBUS_ENGINE_DIR)/$(C_ENGINE_NAME).new
	@$(SUDO) mv -f $(IBUS_ENGINE_DIR)/$(C_ENGINE_NAME).new $(IBUS_ENGINE_DIR)/$(C_ENGINE_NAME)
	@$(SUDO) install -m 755 $(TARGET_DIR)/$(RUST_LIB_NAME) $(LIB_DIR)/$(RUST_LIB_NAME).new
	@$(SUDO) mv -f $(LIB_DIR)/$(RUST_LIB_NAME).new $(LIB_DIR)/$(RUST_LIB_NAME)
	@$(SUDO) cp devanagari-smart.xml $(IBUS_COMPONENT_DIR)/
	@if [ -f data/akshar.model ]; then \
		echo "Installing model: data/akshar.model -> $(DATA_DIR)/akshar.model"; \
		$(SUDO) cp data/akshar.model $(DATA_DIR)/akshar.model; \
	fi
	@$(SUDO) ldconfig
	@echo "\nInstallation complete. Run 'make restart-ibus' (without sudo) to reload IBus."

restart-ibus:  ## Restart user IBus daemon (run WITHOUT sudo).
	@echo "Restarting IBus..."
	@-timeout 5 ibus restart 2>/dev/null || true
	@rm -f ~/.cache/ibus/bus/* 2>/dev/null || true
	@echo "Done. If the engine does not appear in keyboard settings, log out and back in."

uninstall:  ## Remove Akshar IME from system directories.
	@echo "Uninstalling Akshar Devanagari IME..."
	@sudo rm -f $(IBUS_ENGINE_DIR)/$(C_ENGINE_NAME)
	@sudo rm -f $(LIB_DIR)/$(RUST_LIB_NAME)
	@sudo rm -f $(IBUS_COMPONENT_DIR)/devanagari-smart.xml
	@sudo rm -rf $(DATA_DIR)
	@sudo ldconfig
	@echo "Uninstallation complete. Run 'make restart-ibus' to finish."

reinstall: uninstall install  ## Reinstall the engine.

# --- Data Pipeline & Training ---

data-prepare:  ## Build Nepali word-pair splits: data/pairs/{train,valid,test}.jsonl.
	@cargo run --release --bin prepare_pairs -- $(if $(RAW),--raw $(RAW),) \
		$(if $(ASSUME_SOURCE),--assume-source $(ASSUME_SOURCE),)

lexicon:  ## Build the Nepali lexicon automaton (data/lexicon.bin).
	@cargo run --release --bin build_lexicon -- $(if $(CORPUS),--corpus $(CORPUS),) \
		$(LEXICON_ARGS)
	@ls -lh data/lexicon.bin

PAIRS ?= 500000
EPOCHS ?= 5
train:  ## Train model (PAIRS=500000 by default; PAIRS=0 for all pairs).
	@cargo run --release --bin train -- --reranker-pairs $(PAIRS) --epochs $(EPOCHS) --iterations 12

train-wasm:  ## Train the WASM container the browser build serves -> data/akshar_wasm.model.
	@cargo run --release --bin train -- --wasm --reranker-pairs $(PAIRS) --epochs $(EPOCHS) --iterations 12
	@echo ""
	@echo "Now evaluate it before releasing anything:"
	@echo "  make eval SPLIT=test MODEL=data/akshar_wasm.model"

calibrate:  ## Calibrate heuristic/learned blend weights on validation set.
	@cargo run --release --bin calibrate_blend -- --model data/akshar.model --out data/akshar.model

promote:  ## Prune model to fit 25MB container budget.
	@cargo run --release --bin prune_lm -- --model data/akshar.model \
		--trigram-threshold $(DESKTOP_TRIGRAM_THRESHOLD) --out data/akshar.model.tmp
	@mv data/akshar.model.tmp data/akshar.model
	@ls -lh data/akshar.model

model: promote calibrate  ## Prune trained LM within budget, then calibrate blend weights on validation set.

# --- Evaluation ---

SPLIT ?= test
eval:  ## Evaluate the Nepali benchmark on data/pairs/$(SPLIT).jsonl (SPLIT=valid|test).
	@cargo run --release --bin eval_langs -- --dataset data/pairs/$(SPLIT).jsonl \
		$(if $(MODEL),--model $(MODEL),) $(if $(K),--k $(K),) $(if $(JSON),--json $(JSON),)

eval-session:  ## Cold vs. adaptive-learning session accuracy on held-out sentences.
	@cargo run --release --bin eval_session -- $(if $(MODEL),--model $(MODEL),)

eval-stratified:  ## Stratified multi-strata benchmark (Native, Inflected, Social Media, English, Homographs).
	@cargo run --release --bin eval_stratified -- $(if $(MODEL),--model $(MODEL),) $(if $(INTERACTIVE),--interactive,)

eval-interactive:  ## Interactive CLI harness for real-time typing and suggestion testing.
	@cargo run --release --bin eval_stratified -- --interactive $(if $(MODEL),--model $(MODEL),)

# --- WebAssembly ---

wasm:  ## Build WASM engine package (packages/engine-wasm/pkg).
	@bash packages/engine-wasm/build.sh

wasm-clean:  ## Clean WASM build artifacts.
	@rm -rf packages/engine-wasm/pkg

# --- Utilities ---

clean:  ## Clean cargo build artifacts and temporary files.
	@cargo clean
	@rm -f data/*.tmp data/smoke.model

reset-learning:  ## Reset user learned dictionary.
	@rm -f $${XDG_CONFIG_HOME:-$$HOME/.config}/akshar-devanagari/user_dictionary.bin
	@echo "User learned dictionary reset."

release-upload:  ## Attach locally-trained models to an existing release (TAG=v1.3.0).
	@if [ -z "$(TAG)" ]; then echo "Usage: make release-upload TAG=v1.3.0"; exit 1; fi
	@gh release view $(TAG) >/dev/null 2>&1 \
		|| { echo "release $(TAG) does not exist."; \
		     echo "Push the tag first and let the Release workflow create it;"; \
		     echo "CI builds the native and WASM artifacts, the models cannot be built there."; \
		     exit 1; }
	@missing=0; \
	for f in data/akshar.model data/akshar_wasm.model; do \
		if [ ! -f "$$f" ]; then echo "missing: $$f"; missing=1; fi; \
	done; \
	if [ "$$missing" = "1" ]; then \
		echo ""; \
		echo "  Build the models first:"; \
		echo "    make train && make model   # data/akshar.model"; \
		echo "    make train-wasm             # data/akshar_wasm.model"; \
		exit 1; \
	fi
	@echo "Uploading models to $(TAG)..."
	@gh release upload $(TAG) data/akshar.model data/akshar_wasm.model
	@echo ""
	@echo "No --clobber: a published release is immutable. To ship different"
	@echo "bytes, cut a new version instead of overwriting this one."
	@echo "Next: make release-checksums TAG=$(TAG)"

release-checksums:  ## Download a release and attach SHA256SUMS (TAG=v1.3.0).
	@if [ -z "$(TAG)" ]; then echo "Usage: make release-checksums TAG=v1.3.0"; exit 1; fi
	@rm -rf dist/checksums && mkdir -p dist/checksums
	@gh release download $(TAG) --dir dist/checksums --clobber
	@cd dist/checksums && sha256sum $$(ls | grep -v '^SHA256SUMS$$') > SHA256SUMS
	@gh release upload $(TAG) dist/checksums/SHA256SUMS --clobber
	@echo "Attached SHA256SUMS to $(TAG):"
	@cat dist/checksums/SHA256SUMS

help:  ## Show this help message.
	@echo "Akshar Devanagari IME"
	@echo "====================="
	@echo "Usage: make [target]"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'