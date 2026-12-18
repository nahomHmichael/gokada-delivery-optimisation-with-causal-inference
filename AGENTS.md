# Working on gokada-delivery-optimisation-with-causal-inference

Separate orders from driver opportunities. Reproduce the synthetic analysis with seed 19 and 1500 rows. State adjustment assumptions before interpreting estimated effects.

## Local checks

After the README setup, run from the repository root.

```sh
python -m unittest discover -s tests
```

The [verification workflow](.github/workflows/causal-demo.yml) retains `results/report.json` for seven days after a successful run. Report skipped integration checks separately.
