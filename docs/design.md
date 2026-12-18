# Design: Switchback experiment on NYC ride demand

One page, written before any result was seen. The success threshold below is fixed and will not change after the analysis.

> **Simulation note.** No real intervention happened. The experiment runs on real NYC TLC trips (real noise, seasonality and zone differences) with a synthetic treatment effect injected at a known size, so the analysis can be checked against the truth.

## 1. Question and decision

**Product question:** Should we launch a driver positioning bonus that pays drivers to be online in high-demand areas?

**Decision:** Launch city-wide if completed trips per hour rise by at least the threshold below and no guardrail gets worse. Otherwise do not launch, or redesign the bonus.

## 2. Success metric

| | |
|---|---|
| **Primary metric** | Completed trips per hour in a cluster, counted by `request_datetime` |
| **Guardrails** | Rider wait time (`pickup_datetime - request_datetime`); driver pay per hour (`driver_pay`) |
| **Success threshold** | Lift of at least **+2%** in the primary metric |
| **Decision rule** | Launch if the lower bound of the 95% CI of the lift is above 0, the point estimate is at least +2%, and neither guardrail worsens by more than 2% |
| **Error rates** | Two-sided α = 0.05, power ≥ 80% at a true lift of +2% |

Why this metric: it is tied directly to revenue, it can be measured from TLC data, and dividing by hours makes blocks comparable. Trips per rider is not possible: TLC has no rider IDs.

## 3. Data

- **Source:** NYC TLC High Volume For-Hire Vehicle records, Lyft only (`HV0005`), aggregated to zone × hour (the existing pipeline)
- **Experiment window:** Mon 15 Sep – Sun 28 Sep 2025, two full weeks with no federal holidays
- **Pre-period for CUPED:** Mon 8 Sep – Sun 14 Sep 2025, the week before the experiment. The covariate of every experiment hour is the same cluster and hour of the week in that week, so it can never contain treated hours
- **Known problems:** TLC records completed trips only, so unfulfilled requests are invisible. The UN General Assembly (from 22 Sep) affects Midtown traffic in the second week.

## 4. Approach

**Why not randomize riders 50/50.** Riders compete for the same drivers. If treated riders get more trips, control riders get fewer, which inflates the measured effect (interference, a SUTVA violation). TLC also has no rider IDs.

**Design: switchback on zone clusters.**

- **Spatial unit:** about 40 clusters of adjacent zones within one borough (k-means on zone centroids, balanced by demand). JFK, LaGuardia and Newark are each their own cluster. Clusters reduce spillover because drivers often cross the small taxi-zone borders.
- **Time unit:** 2-hour blocks. Long enough that drivers repositioned by the bonus mostly stay inside the block (carryover), short enough to give many units.
- **Assignment:** in each cluster and each day, exactly 6 of the 12 blocks are treated, chosen at random. This balances treatment across hours and days. Seed fixed and saved.
- **Units:** about 40 clusters × 168 blocks = 6,720 cluster-blocks.

**Simulated effect:** a true lift of +3% in treated blocks, plus a carryover of 30% of that lift into the first hour after a treated block, so the analysis faces a realistic bias.

**Analysis:**

1. Difference in means of trips per hour, treated vs control, reported as % lift with a 95% CI
2. Regression with cluster and block (time) fixed effects, standard errors clustered by cluster
3. CUPED: the covariate is the same cluster and hour of the week in the pre-period
4. Randomization inference (re-shuffle the assignment 1,000 times) as a check on the CI
5. Heterogeneous effects: by borough and by demand tier (top, middle and bottom third of clusters)

## 5. Alternatives considered

| Alternative | Why not chosen |
|---|---|
| Rider-level A/B test | Interference through shared drivers; no rider IDs in TLC |
| Single zone × single hour | Too much spatial and temporal spillover |
| Geo test (whole boroughs) | Only 5 units: far too little power |
| 1-hour or 4-hour blocks | Compared in the power analysis; 2 hours is the starting point |

## 6. Risks

| Risk | How we would notice | Mitigation |
|---|---|---|
| Carryover between blocks | Effect in the first hour after treated blocks | Sensitivity analysis dropping the first hour of each block |
| Spillover between clusters | Control clusters next to treated ones look different | Compare control clusters by number of treated neighbours |
| Novelty effect | Lift shrinks from week 1 to week 2 | Report the effect by week |
| Imbalance by chance | Pre-period trips differ between arms | Check balance on the pre-period; CUPED corrects for it |
| Too little power | Wide CI | Power analysis before the experiment sets clusters and block length |
