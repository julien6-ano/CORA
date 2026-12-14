# CORA experimental reproduction

This repository contains the CORA implementation, experiment configurations,
analysis scripts, tests and selected recorded results for the JaxNav and
BRASIER studies. Manuscript sources and the BRASIER simulator are not included;
BRASIER is maintained in a separate repository.

## Dependencies

CORA uses Python 3.12. The JaxMARL dependency is pinned as a Git submodule:

```bash
git submodule update --init --recursive
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pip install --no-deps -e ./third_party/JaxMARL
```

BRASIER is a separate dependency. Obtain a checkout of the BRASIER repository
at commit `6940c356bfe4b0ba8884f27a173b28df6595f75d` and set
`CORA_BRASIER_DIR` to the checkout directory before running BRASIER-dependent
code:

```bash
export CORA_BRASIER_DIR=/path/to/BRASIER
```

The [anonymous BRASIER repository](https://anonymous.4open.science/r/BRASIER-BD54/)
is separate. CORA checks the simulator source files against the recorded
hashes; its own adapter remains in this repository.

## Experiment material

- `src/cora/` contains CORA and its experiment adapters.
- `configs/` contains selected protocols, seals and a frozen analysis snapshot.
- `scripts/` and `tests/` contain selected experiment and analysis tools.
- `outputs/` and `evidence/` contain selected recorded results and audits.
- `docs/` describes the protocols, assumptions and observed limitations.

See [evidence/README.md](evidence/README.md) for the available result files
and their limits. Full episode banks and all historical traces are not included.
Some sealed historical protocols expect earlier paths and source hashes; the
external-dependency setup does not by itself reproduce those seals or establish
an exact replay of every campaign.
