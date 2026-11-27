# epidemic-intel

Outbreak analytics over a line list: epidemic curve, nowcast of the incomplete tail, Cori-method Rt, both case fatality ratios, and health zone geography. Runs on synthetic data. 40 tests, no network, no API key.

---

## The problem this addresses

Outbreak response teams do not lack data. They lack a defensible reading of the data they already have, fast enough to act on it. Four failures recur, and none of them are exotic:

**The epidemic curve falls at the right-hand edge, every day, in every outbreak.** Cases with recent onset have not been reported yet. Someone reads the fall as a decline. Two weeks later the same days have twice the cases, and the response has lost two weeks.

**The case fatality ratio gets briefed naively.** Deaths over all cases, during an active outbreak, understates the ratio because cases counted today may die next week. The figure rises on revision and confidence in the whole reporting chain drops with it.

**Rt gets quoted as a point estimate.** At low case counts the estimate is dominated by whatever prior the tool ships with, and a transmission chain is declared closed on a number that was never informative.

**Nobody can reconstruct what was known on a past date.** Without that, no estimate can be evaluated after the fact, and every argument about whether the response was slow becomes unresolvable.

Each has a known method behind it. They persist because the tooling in the field does not implement them. This repository implements them, with the citations attached.

## What it does

- **Nowcasts the truncated tail** and refuses to adjust below a coverage floor, because a day where 15 percent has been reported needs a multiplier too large to publish honestly.
- **Estimates Rt by the Cori method** and suppresses the windows that overlap the reporting-delay tail rather than reporting a number biased downwards.
- **Reports both case fatality ratios** with the count of unresolved outcomes, because the gap between them is the information.
- **Answers as of any past date**, filtering on report date, so any figure the system ever produced can be reconstructed and audited.

## The dashboard

![Dashboard](docs/dashboard.png)

Blue is complete, orange is the incomplete window with the nowcast estimate and its interval. That distinction is the single most important thing on the page.

## Run it

```bash
git clone https://github.com/wachisai/epidemic-intel
cd epidemic-intel
pip install -r requirements.txt

python scripts/generate_outbreak.py     # synthetic line list into SQLite
python scripts/report.py                # situation report
python -m pytest -q                     # 40 tests

streamlit run app/dashboard.py          # dashboard
uvicorn src.api:app --reload            # API at /docs
```

Reconstruct the picture as the response would have seen it on a past date:

```bash
python scripts/report.py --as-of 2026-06-01
```

## What the situation report looks like

```
REPORTING DELAY
Median onset to report  4 days
90th percentile         10 days

The last 9 days of the epidemic curve are incomplete (from 2026-07-09).
Estimated cases with onset already but not yet reported: 9
Any apparent decline in that window is a reporting artefact until proven otherwise.

  onset date    observed  reported so far   nowcast (95%)
  2026-07-13           3             77%   3.9  [3.0, 6.0]
  2026-07-15           3             61%   4.9  [3.0, 8.4]
  2026-07-17           1             40%   2.5  [1.0, 6.3]

CFR, naive               28.8%   deaths / all cases
CFR, resolved outcomes   30.5%   deaths / (deaths + recoveries)
```

## Methods, and where they come from

| Estimator | Method | Reference |
| --- | --- | --- |
| Rt | Cori sliding window, Gamma(1, 5) prior | Cori et al., Am J Epidemiol 2013;178(9):1505-12 |
| Serial interval | Gamma, mean 15.3 d, SD 9.3 d | WHO Ebola Response Team, N Engl J Med 2014;371:1481-95 |
| Nowcast | Empirical reporting delay, right-truncation adjustment | Lawless, Can J Stat 1994;22(1) |
| CFR | Naive and resolved-outcome | Ghani et al., Am J Epidemiol 2005;162(5):479-86 |

Every one is implemented in `src/epi.py` or `src/nowcast.py` with the assumptions the caller inherits written into the docstring, not buried.

## Verification

The estimators are the part that can be quietly wrong. A dashboard that renders is not evidence that the number on it is right, so each estimator is checked against an independently known answer rather than against its own output.

- **Rt is recovered from a deterministic renewal series** at R = 0.7, 1.0, 1.5 and 2.2, to within 5 percent.
- **The prior bias at low case counts is asserted as a property**, not hidden. On a decaying outbreak with a handful of cases a week, Rt reads high because the Gamma(1, 5) prior has mean 5. That test exists so the behaviour is not later mistaken for a bug.
- **Nowcast lower bounds can never fall below what was already observed**, and the coverage floor is tested by constructing a case where it must refuse.
- **The generator is tested for right-truncation.** If it produced a flat line, the nowcast tests would pass while proving nothing.
- **Haversine is checked against a known distance**, Nairobi to Mombasa.

## Design decisions worth defending

**SQLite by default, PostGIS schema in `docs/`.** An outbreak line list is thousands of rows, and the spatial operations a response actually needs are aggregation by health zone and distance to the nearest treatment centre. Both are exact in a few lines of Python at that scale. Requiring a reviewer to stand up a spatial database before they can run the code buys nothing. `docs/postgis-schema.sql` is there for when the constraints change.

**The delay distribution is empirical, not parametric.** Reporting delay in a response is driven by how many teams are in the field this week, not by a distributional family, and it shifts when the response scales up. A fitted gamma looks more sophisticated and is more wrong.

**The synthetic data comes from a branching process, not from random draws.** Independent daily draws would have none of the autocorrelation the Rt estimator assumes, so the tests would pass against data that cannot exist. The generator also conditions on establishment: with negative binomial offspring most filovirus introductions fade out in a few generations, and simulating those is technically correct and useless.

**`as_of` filters on report date, not onset date.** That is the only fair way to ask whether an estimate would have been useful at the time.

## What this does not do

- **It is not a real outbreak and contains no real data.** Every case is fabricated by `src/simulate.py`. Parameters are drawn from published Bundibugyo ebolavirus characteristics so the data behaves like outbreak data. The health zone names and coordinates are invented.
- **It does not forecast.** Projecting an outbreak forward is a different problem with different evidence requirements, and a projection placed beside a reconstruction gets read with the same confidence as the reconstruction. Nothing here predicts.
- **It has no data protection layer.** Running this on a real line list would require a lawful basis for processing, a named data controller, agreements with the ministry that owns the surveillance data, retention and access rules, and country ethics approval. None of that is in this repository, and no amount of code quality substitutes for it.
- **It is not validated against any response.** Nothing here has been evaluated for whether it changed a decision, shortened a detection interval, or improved an outcome. It demonstrates method.
- **The nowcast interval understates uncertainty.** It treats the observed count as binomial given coverage, holding the delay distribution itself fixed. A full treatment would propagate uncertainty in the delay distribution too. Stated in `src/nowcast.py` so nobody mistakes it for a posterior.
- **Under-ascertainment is simulated but not corrected.** Cases that never reach the line list are absent from every figure. Correcting for that needs a capture-recapture design or a serosurvey, neither of which is a software problem.
- **The API has no authentication.** It is read-only over synthetic data. It is not deployment-ready.

## Layout

```
src/models.py     The line list. Three dates that are not interchangeable.
src/epi.py        Epidemic curve, Cori Rt, both CFRs, attack rates.
src/nowcast.py    Right-truncation adjustment with a refusal threshold.
src/simulate.py   Branching-process outbreak generator.
src/spatial.py    Haversine, zone summaries, distance to treatment.
src/store.py      SQLite repository with as-of reconstruction.
src/api.py        Read-only FastAPI. Every endpoint takes as_of.
app/dashboard.py  Streamlit. Incomplete window drawn differently.
scripts/          Generate, and print the situation report.
docs/PRD.md       The design document, including what was left out.
docs/postgis-schema.sql   Deployment schema, with the constraints in the database.
tests/            40 tests against independently known answers.
```

## Licence

MIT. See [LICENSE](LICENSE).

Built by [Wachira Ngatia](https://wachisai.github.io). Personal work, outside any client engagement.
