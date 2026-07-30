# ATTEST-FL — Makefile
#
# docs/PLAN.md §12 (CLAUDE.md §12) specifies the full target set:
#   setup | chain | test | run | grid | figures | abi
#
# Only `setup` and its `check-tools` dependency are implemented, because only
# those are valid at Phase 0. The remaining targets are NOT declared here as
# stubs: a target that exists but does nothing invites a future session to
# mistake it for a passing check. Each is added by the phase that implements
# it — see SUMMARY.md "Denied/deferred/refused".
#
# `setup` here is also narrower than the §12 description "venv + pip + forge
# install + node install". `forge install` needs contracts/ (Phase 4) and the
# node install needs frontend/ (Phase 7, blocked until Gate 2). Both are
# deferred to those phases; this target does the venv + pip work and verifies
# the toolchain is present.

PYTHON := python3.12
VENV   := .venv
PIP    := $(VENV)/bin/pip
PY     := $(VENV)/bin/python

# docs/PLAN.md §8.1
PIP_PACKAGES := torch torchvision numpy scipy pandas matplotlib \
                web3 eth-account eth-abi fastapi uvicorn \
                pydantic sqlalchemy pytest ruff mypy tqdm pyyaml

.PHONY: setup check-tools

## Verify the host toolchain matches the governing documents. Fails loudly
## rather than silently substituting a different version.
check-tools:
	@echo "=== toolchain check ==="
	@command -v $(PYTHON) >/dev/null 2>&1 || { \
	  echo "FAIL: $(PYTHON) not found."; \
	  echo "  CLAUDE.md §10 mandates Python 3.12. Install it, e.g.:"; \
	  echo "    pyenv install 3.12 && pyenv local 3.12"; \
	  echo "  Not substituting another version — see SUMMARY.md, Open issues."; \
	  exit 1; }
	@echo "PASS: $(PYTHON) $$($(PYTHON) --version 2>&1 | awk '{print $$2}')"
	@command -v forge >/dev/null 2>&1 || { \
	  echo "FAIL: forge not found."; \
	  echo "  docs/PLAN.md §8.1 requires the Foundry toolchain:"; \
	  echo "    curl -L https://foundry.paradigm.xyz | bash && foundryup"; \
	  exit 1; }
	@echo "PASS: forge $$(forge --version 2>&1 | head -1)"
	@command -v node >/dev/null 2>&1 || { \
	  echo "FAIL: node not found. docs/PLAN.md §8.1 requires v20 or newer."; \
	  exit 1; }
	@echo "PASS: node $$(node --version)"

## Create the virtualenv and install Python dependencies (docs/PLAN.md §8.1).
setup: check-tools
	@echo "=== creating $(VENV) ==="
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install $(PIP_PACKAGES)
	@echo "=== verification (docs/PLAN.md §8.1) ==="
	@$(PY) -c "import torch; print('torch', torch.__version__, '| MPS available:', torch.backends.mps.is_available(), '(informational — MPS is NOT used, see CLAUDE.md §4)')"
	@echo "setup complete."
