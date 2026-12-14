# Contributing to UniCSI

A small, reproducible example is the most useful starting point for a bug report. For changes to a dataset split, a training objective or an evaluation protocol, please open an issue first so we can discuss how the change affects comparability.

## Report a problem

- Include the Git commit, Python and PyTorch versions, and the command that reproduces the problem. For GPU issues, include the GPU model, CUDA version and number of processes.
- Describe the expected and observed behavior. Include the shortest relevant traceback.
- For data issues, give the source key, split, tensor shapes and mask shapes. Use synthetic tensors when possible. Remove personal paths, credentials and participant identifiers from logs.

## Make a change

1. Fork the repository and create a topic branch from `main` in your clone.
2. Follow the [setup instructions](README.md) for the part of the project you are changing. The protocol checks below need only Python 3.10.
3. Keep each pull request focused. Add a regression test under `test/` for pipeline changes or `examples/tests/` for the standalone example.
4. Update the [README](README.md) or [data guide](DATA.md) when commands or input formats change.

### Preserve reproducibility

- Keep existing split identifiers and their membership stable. Give a changed split its own version and document how it was generated.
- For Device+, keep new devices out of pretraining, downstream fitting and validation. Use the same selected weights for both test configurations.
- Preserve the input contract recorded with a checkpoint. Document any change to frequency sampling, link ordering, padding masks or normalization.
- Keep module imports free of training runs and data downloads. The registry imports modules during setup.

## Test your change

Run these checks from the repository root.

```bash
python -m unittest test.test_release -v
git diff --check
git diff --cached --check
```

For model or example changes, run the relevant tests with the dependencies in [requirements.txt](requirements.txt) installed.

```bash
python -m unittest discover -s test -v
python examples/demo.py
(cd examples && python -m unittest discover -s tests -v)
```

If you have the prepared stores, set `CSI_DATA_ROOT` as described in [DATA.md](DATA.md). Check paths with `python train.py --check-data`. To run the optional data integration tests, use `CSI_TEST_REAL_DATA=1 python -m unittest test.test_classification_data_contract -v`.

## Submit a pull request

Describe the change, link any related issue and list the checks you ran, including skips or unavailable hardware. For reported metrics, include the preset, split, seed, checkpoint selection rule and evaluation protocol. Flag any incompatibility with existing checkpoints.

Review the staged diff before committing. Keep recordings, participant data, checkpoints, private configuration and run logs out of Git. For third-party code, include its source, applicable license and attribution. Mark modified upstream files and update [NOTICE](NOTICE) when appropriate.

By submitting a contribution, you agree to provide it under the project's [Apache License 2.0](LICENSE) and confirm that you have the right to do so.
