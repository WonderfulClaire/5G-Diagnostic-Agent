# Contributing to 5G-Diagnostic-Agent

Contributions are welcome—especially protocol edge-case tests, verifier/reward-audit checks, documentation improvements, and reproducible synthetic fixtures.

## Ground Rules

1. **No restricted or private data**: Never commit proprietary TeleLogs samples, real operator logs, API keys, or model weights.
2. **Honest evaluation boundaries**: Separate synthetic-data gains from real-network claims, and keep failed runs auditable.
3. **Verify before opening a PR**:

```bash
make setup-test
make test
```

If you modify reward routing or validation reporting, add or update unit tests under `tests/recipes/telelogs/`.
