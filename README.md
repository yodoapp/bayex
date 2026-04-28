# bayex

Bayesian machine learning for Go — online, stateful, no raw data stored.

```
go get github.com/placeholder/bayex
```

## A/B Testing

### Binary metric (conversion rate)

Use `NewBinaryABTest` when values are exactly 0 or 1.

```go
test := bayex.NewBinaryABTest()

test.RecordAll("control",   []float64{0, 0, 1, 0, 0, 1, 0, 0, 0, 1})
test.RecordAll("variant_b", []float64{1, 0, 1, 1, 0, 1, 0, 1, 0, 1})

result, err := test.Analyze()
if err != nil {
    log.Fatal(err)
}

fmt.Println(result.Recommendation)
// → "variant_b" is likely the best variant (82% probability).

for _, v := range result.Variants {
    fmt.Printf("%s: mean=%.1f%%  90%% CI [%.1f%%, %.1f%%]  P(best)=%.0f%%\n",
        v.Name, v.Mean*100, v.CredibleLow90*100, v.CredibleHigh90*100, v.ProbBest*100)
}
```

### Continuous metric (revenue, latency, session duration…)

Use `NewContinuousABTest` for any real-valued metric. The model uses a
Normal-Gamma conjugate with Student-t predictive — correct for small samples
and any scale, no normalisation needed.

```go
test := bayex.NewContinuousABTest()

test.RecordAll("control",   []float64{12.5, 0, 45.0, 0, 28.0})
test.RecordAll("variant_b", []float64{18.0, 52.0, 0, 67.5, 33.0})

result, _ := test.Analyze()
fmt.Println(result.Recommendation)
// → "variant_b" is likely the best variant (79% probability).
```

> **Why two constructors?** Requiring an explicit choice avoids the classic
> footgun where a revenue of €1.00 would be silently treated as a binary
> conversion event.

## Online Predictive Model

`Model` learns from labelled `Observation`s online (O(1) per update, no raw
data stored) and returns calibrated probability estimates with 90% credible
intervals.

**`Measured` must be in [0, 1].** It represents the probability — or
frequency — of the event you want to predict. For binary outcomes (click /
no-click, convert / no-convert) this is naturally 0 or 1. For continuous
outcomes use a `Scaler` (see below).

```go
m := bayex.New()

m.ObserveAll([]bayex.Observation{
    {Features: bayex.Features{"plan": "pro",  "country": "IT", "age": 32}, Measured: 1},
    {Features: bayex.Features{"plan": "free", "country": "US", "age": 24}, Measured: 0},
    {Features: bayex.Features{"plan": "pro",  "country": "IT", "age": 45}, Measured: 1},
    {Features: bayex.Features{"plan": "free", "country": "IT", "age": 19}, Measured: 0},
    {Features: bayex.Features{"plan": "pro",  "country": "US", "age": 38}, Measured: 1},
})

r := m.Predict(bayex.Features{"plan": "pro", "country": "IT", "age": 35})
fmt.Printf("P(convert) = %.1f%%  90%% CI [%.1f%%, %.1f%%]  (%s confidence)\n",
    r.Probability*100, r.CredibleLow90*100, r.CredibleHigh90*100, r.Confidence)

for _, f := range r.TopFactors {
    fmt.Printf("  %-12s  contribution=%+.3f\n", f.Name, f.Contribution)
}
```

### Feature types

Values are detected automatically:

| Go type | Treated as |
|---------|-----------|
| `float64`, `int`, `int32`, `int64`, … | Continuous (online SGD logistic regression) |
| `string` | Categorical (empirical rate + Laplace smoothing) |
| `bool` | Boolean (two-category categorical) |

### Normalising continuous outcomes

When `Measured` comes from a continuous distribution (revenue, LTV, time-on-site),
scale it to [0, 1] before training. bayex ships two online scalers that update
incrementally and serialise alongside the model.

**`MinMaxScaler`** — maps to [0, 1] via running min/max. Best when the value
range is relatively stable (e.g. bounded scores, percentages).

```go
scaler := bayex.NewMinMaxScaler()
m := bayex.New()

// training — FitTransform updates the range and scales
revenue := 74.50
m.Observe(bayex.Observation{
    Features: bayex.Features{"plan": "pro", "country": "IT"},
    Measured: scaler.FitTransform(revenue),
})

// prediction — Transform uses the frozen range, does not update it
r := m.Predict(bayex.Features{"plan": "pro", "country": "IT"})
```

**`StandardScaler`** — online z-score followed by sigmoid. More robust when
the range is unbounded or has outliers (latency spikes, viral revenue).

```go
scaler := bayex.NewStandardScaler()

m.Observe(bayex.Observation{
    Features: bayex.Features{"tier": "enterprise"},
    Measured: scaler.FitTransform(latencyMs),
})
```

### Serialisation

Save both model and scaler together so the normalisation state is preserved
across restarts.

```go
// Save
modelBytes, _ := json.Marshal(m.Weights())
scalerBytes, _ := json.Marshal(scaler)
os.WriteFile("model.json",  modelBytes,  0644)
os.WriteFile("scaler.json", scalerBytes, 0644)

// Restore
modelData,  _ := os.ReadFile("model.json")
scalerData, _ := os.ReadFile("scaler.json")

var w bayex.Weights
json.Unmarshal(modelData, &w)
m = bayex.NewFromWeights(&w)

var s bayex.MinMaxScaler   // or StandardScaler
json.Unmarshal(scalerData, &s)
```

### Feature importance

```go
for _, fw := range m.FeatureWeights() {
    fmt.Printf("%-12s  coeff=%+.3f  stddev=%.3f  n=%d\n",
        fw.Name, fw.Mean, fw.StdDev, fw.N)
}
```

## Realistic example — churn scoring

```go
scaler := bayex.NewMinMaxScaler()
m := bayex.New()

type Event struct {
    Plan        string
    DaysActive  int
    SupportOpen bool
    ChurnedIn30 float64 // 0 or 1
}

for _, e := range loadHistoricalEvents() {
    m.Observe(bayex.Observation{
        Features: bayex.Features{
            "plan":         e.Plan,
            "days_active":  e.DaysActive,
            "support_open": e.SupportOpen,
        },
        Measured: e.ChurnedIn30,
    })
}

// Score a live user
r := m.Predict(bayex.Features{
    "plan":         "free",
    "days_active":  3,
    "support_open": true,
})
fmt.Printf("churn risk: %.0f%%  [%.0f%%, %.0f%%]\n",
    r.Probability*100, r.CredibleLow90*100, r.CredibleHigh90*100)
```

## Design

- **Online learning** — all models update in O(1); no data is ever stored.
- **Uncertainty on everything** — every prediction includes a 90% credible interval; A/B variants include P(best).
- **Correct small-sample behaviour** — Student-t predictive for continuous A/B metrics; Laplace smoothing for categorical features.
- **Thread-safe** — `ABTest` and `Model` are safe for concurrent use without external locking.
- **Serialisable** — the full learned state marshals to JSON and restores exactly. Scalers serialise independently.
- **Zero dependencies** — pure Go standard library.
