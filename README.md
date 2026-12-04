# Delivery proximity and fulfillment

This project examines how driver proximity relates to fulfillment. The
historical notebooks explore Lagos delivery data. The reproducible runnable
demo uses synthetic orders and driver opportunities.

## Run locally

Requires Python 3.11 or newer. The demo and tests use the standard library,
so they run independently of the historical notebook dependencies.

```powershell
python -m unittest discover -s tests -v
python -m delivery_causal --rows 1500 --seed 19 --output results
```

If you use uv, select Python 3.12 with
`uv run --no-project --python 3.12 python -m delivery_causal`.
The default demo generates reproducible sample CSVs with artificial IDs and
coordinates, a feature CSV without coordinates or IDs, a Graphviz DOT
graph, and a JSON report. Graphviz is optional for rendering the graph.

## Analysis

1. Join driver opportunities to orders on `order_id = trip_id`. Require
   unique order IDs. Unmatched opportunities are excluded. Each matched
   driver opportunity contributes a row, so multiple opportunities for one
   order may share order attributes.
2. Derive great-circle route and driver distances, start-time weekend and
   peak indicators, duration, and speed. Times must be in one consistent
   timezone. A fulfilled opportunity means an accepted request with at
   least 10 minutes between start and end, preserving the notebook's proxy.
   The graph does not use action, duration, or speed as predictors because
   they occur after dispatch or define the outcome.
3. Fit a binary graph by choosing the parent set with the highest Bayesian
   information criterion score for each node under fixed causal order
   constraints. Calendar features precede route length, proximity, and
   fulfillment. No edge can leave fulfillment or reverse that ordering.
   Refit on 12 seeded subsets at each of 50%, 70%, and 90% of the data;
   report mean edge Jaccard overlap with the full graph and per-edge
   selection rates. A frequent learned edge is an association that survives
   these resamples under the declared constraints.
4. Estimate the contrast between all opportunities having a driver within
   1 km and all opportunities having one farther away. Standardize
   conditional fulfillment rates over observed weekend, peak, and route
   length strata, using a 3 km route-length threshold. These covariates are
   prespecified and are not selected from the learned graph. If one exposure
   is absent in an observed stratum the analysis stops. The report includes
   the smallest exposure cell count.

The original notebooks asked about moving drivers, anticipating demand,
changing driver hours, and adding drivers. This demo evaluates one simpler
proximity intervention. With 1,500 opportunities and seed 19, adjusted
fulfillment was 62.2% if all drivers were nearby and 42.2% if all were
farther away, a +20.0 percentage-point contrast. The synthetic generator's
known contrast is +22 points. Mean edge Jaccard overlap with the full fit
was 0.756, 0.861, and 0.917 at the three subset fractions. These numbers
describe the synthetic demo.

## Run with your own data

```powershell
python -m delivery_causal --orders path/to/orders.csv --drivers path/to/drivers.csv --output results/private
```

The order CSV expects `trip_id`, `trip_start_time`, `trip_end_time`,
`trip_origin_lat`, `trip_origin_long`, `trip_destn_lat`, and
`trip_destn_long`. Use ISO timestamps and decimal degrees. The driver CSV
expects `order_id`, `lat`, `lng`, and `driver_action`.
A blank end time cannot satisfy the fulfillment definition. Real CSVs may
contain sensitive location information, so use data you are authorized to
process and keep it out of the repository.

The observational estimate requires consistency, overlap, no unmeasured
confounding, and no interference between opportunities. Traffic, zones,
market demand, courier availability and other dispatch decisions can violate
these assumptions. The demo applies no cluster or uncertainty adjustment.
Its edge resampling uses the synthetic one-opportunity-per-order setup.
For multi-opportunity real data, redesign resampling around orders or time
blocks. Area-wide relocation can change availability for other requests,
so this estimate cannot validate a fleet-wide dispatch policy.

## Historical work

The original [EDA](notebooks/EDA.ipynb), [CausalNex/NOTEARS exploration](notebooks/causal_modelling.ipynb),
helpers, DVC pointers, and [historical requirements](requirements.txt)
remain available. The old notebooks depend on controlled data and include
manual intermediate files. They are preserved for provenance. The runnable
demo uses an order-constrained BIC graph for binary features and can run
on a clean checkout with synthetic inputs.
