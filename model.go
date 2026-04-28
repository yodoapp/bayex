package bayex

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"sync"

	"github.com/yodoapp/bayex/internal/sgd"
	"github.com/yodoapp/bayex/internal/stats"
)

// featureState holds per-feature learned state.
type featureState struct {
	Kind       string            `json:"kind"`
	SGDData    []byte            `json:"sgd_data,omitempty"`
	Categories map[string][2]int `json:"categories,omitempty"`
	N          int               `json:"n"`
	sgm        *sgd.SGDModel        `json:"-"`
}

func newContFS() *featureState {
	return &featureState{Kind: "continuous", sgm: sgd.New(1)}
}

func newCatFS(kind string) *featureState {
	return &featureState{Kind: kind, Categories: make(map[string][2]int)}
}

func (fs *featureState) ensureSGM() {
	if fs.Kind != "continuous" || fs.sgm != nil {
		return
	}
	if len(fs.SGDData) > 0 {
		if m, err := sgd.Unmarshal(fs.SGDData); err == nil {
			fs.sgm = m
			return
		}
	}
	fs.sgm = sgd.New(1)
}

func (fs *featureState) coeff() float64 {
	switch fs.Kind {
	case "continuous":
		if fs.sgm == nil || fs.sgm.N() == 0 {
			return 0
		}
		return fs.sgm.Coeffs()[0]
	default:
		if len(fs.Categories) == 0 || fs.N == 0 {
			return 0
		}
		var lift float64
		for _, v := range fs.Categories {
			if v[0] > 0 {
				lift += float64(v[1]) / float64(v[0])
			}
		}
		return lift/float64(len(fs.Categories)) - 0.5
	}
}

func (fs *featureState) uncertainty() float64 {
	switch fs.Kind {
	case "continuous":
		if fs.sgm == nil || fs.sgm.N() < 2 {
			return 1.0
		}
		_, hi := fs.sgm.CredibleInterval([]float64{1.0}, 0.90)
		p := fs.sgm.Predict([]float64{1.0})
		d := math.Abs(hi - p) / 1.645
		if d == 0 {
			return 1.0
		}
		return d
	default:
		if fs.N < 2 {
			return 1.0
		}
		return 1.0 / math.Sqrt(float64(fs.N))
	}
}

// ── Weights (custom marshalling to handle SGD sub-models) ────────────────────

func (w *Weights) marshalFeatures() error {
	for _, fs := range w.Features {
		if fs.Kind == "continuous" && fs.sgm != nil {
			fs.SGDData = fs.sgm.Marshal()
		}
	}
	return nil
}

func (w *Weights) unmarshalFeatures() {
	for _, fs := range w.Features {
		fs.ensureSGM()
	}
}

// weightsJSON is the JSON-serialisable form of Weights.
type weightsJSON struct {
	Features map[string]*featureState `json:"features"`
	TotalN   int                      `json:"total_n"`
	Bias     float64                  `json:"bias"`
}

// MarshalJSON implements json.Marshaler for Weights.
func (w *Weights) MarshalJSON() ([]byte, error) {
	w.marshalFeatures()
	return json.Marshal(&weightsJSON{w.Features, w.TotalN, w.Bias})
}

// UnmarshalJSON implements json.Unmarshaler for Weights.
func (w *Weights) UnmarshalJSON(data []byte) error {
	var wj weightsJSON
	if err := json.Unmarshal(data, &wj); err != nil {
		return err
	}
	w.Features = wj.Features
	w.TotalN   = wj.TotalN
	w.Bias     = wj.Bias
	if w.Features == nil {
		w.Features = make(map[string]*featureState)
	}
	w.unmarshalFeatures()
	return nil
}

// ── Model ─────────────────────────────────────────────────────────────────────

// Model learns from observations and answers probability queries.
// Safe for concurrent use. Create with New or NewFromWeights.
type Model struct {
	mu sync.RWMutex
	w  *Weights
}

// New creates a new Model with no prior knowledge.
func New() *Model {
	return &Model{w: &Weights{Features: make(map[string]*featureState)}}
}

// NewFromWeights restores a Model from previously saved weights.
func NewFromWeights(w *Weights) *Model {
	w.unmarshalFeatures()
	return &Model{w: w}
}

// Observe incorporates one new observation. Safe for concurrent use.
func (m *Model) Observe(obs Observation) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.observe(obs)
}

// ObserveAll incorporates a batch of observations.
func (m *Model) ObserveAll(observations []Observation) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, obs := range observations {
		m.observe(obs)
	}
}

func (m *Model) observe(obs Observation) {
	m.w.TotalN++
	outcome := obs.Measured
	n := float64(m.w.TotalN)
	m.w.Bias += (outcome - m.w.Bias) / n

	for key, val := range obs.Features {
		fs := m.w.Features[key]

		switch v := val.(type) {
		case string:
			if fs == nil {
				fs = newCatFS("categorical")
				m.w.Features[key] = fs
			}
			cur := fs.Categories[v]
			cur[0]++
			if outcome >= 0.5 {
				cur[1]++
			}
			fs.Categories[v] = cur
			fs.N++

		case bool:
			if fs == nil {
				fs = newCatFS("boolean")
				m.w.Features[key] = fs
			}
			k := "false"
			if v {
				k = "true"
			}
			cur := fs.Categories[k]
			cur[0]++
			if outcome >= 0.5 {
				cur[1]++
			}
			fs.Categories[k] = cur
			fs.N++

		default:
			x := anyToFloat64(val)
			if fs == nil {
				fs = newContFS()
				m.w.Features[key] = fs
			}
			fs.ensureSGM()
			fs.sgm.Update([]float64{x}, outcome)
			fs.N++
		}
	}
}

// Predict returns the probability of the event for the given context.
func (m *Model) Predict(ctx Features) *Result {
	m.mu.RLock()
	defer m.mu.RUnlock()

	r := &Result{DataPoints: m.w.TotalN}

	if m.w.TotalN == 0 {
		r.Probability    = 0.5
		r.CredibleLow90  = 0.05
		r.CredibleHigh90 = 0.95
		r.Confidence     = ConfidenceLow
		r.Warnings = append(r.Warnings, "model has no observations — returning uninformative prior")
		return r
	}

	logit := stats.Logit(m.w.Bias)

	// Posterior variance of the bias log-odds via delta method:
	//   Var(logit(p̂)) ≈ 1 / (N · p̂ · (1-p̂))
	// Clamped to avoid division by zero when p̂ is near 0 or 1.
	biasClamped := math.Max(1e-6, math.Min(1-1e-6, m.w.Bias))
	varLogit    := 1 / (float64(m.w.TotalN) * biasClamped * (1 - biasClamped))

	var usedKeys []string
	factors := make([]Factor, 0, len(ctx))

	for key, val := range ctx {
		fs := m.w.Features[key]
		if fs == nil {
			r.Warnings = append(r.Warnings,
				fmt.Sprintf("feature %q not seen during training — ignored", key))
			continue
		}
		usedKeys = append(usedKeys, key)

		var contribution, varContrib float64

		switch fs.Kind {
		case "continuous":
			x := anyToFloat64(val)
			fs.ensureSGM()
			if fs.sgm.N() > 0 {
				contribution = fs.sgm.Coeffs()[0] * x
				varContrib   = fs.sgm.VarLogit([]float64{x})
			}
		default:
			sval := fmt.Sprintf("%v", val)
			if v, ok := fs.Categories[sval]; ok && v[0] > 0 {
				smoothed     := (float64(v[1]) + m.w.Bias*5) / (float64(v[0]) + 5)
				contribution  = stats.Logit(smoothed) - stats.Logit(m.w.Bias)
				// Posterior variance via delta method on the smoothed rate:
				//   Var(logit(p̃)) ≈ 1 / (n_eff · p̃ · (1-p̃))
				// where n_eff = n + 5 (the Laplace-smoothed effective count).
				// This correctly widens the CI when n is small.
				nEff         := float64(v[0]) + 5
				pClamped     := math.Max(1e-6, math.Min(1-1e-6, smoothed))
				varContrib    = 1 / (nEff * pClamped * (1 - pClamped))
			}
		}

		logit    += contribution
		varLogit += varContrib
		factors = append(factors, Factor{
			Name:         key,
			Value:        val,
			Contribution: contribution,
		})
	}

	prob := stats.Sigmoid(logit)
	z    := 1.6449
	sig  := math.Sqrt(varLogit)
	lo   := stats.Sigmoid(logit - z*sig)
	hi   := stats.Sigmoid(logit + z*sig)

	sort.Slice(factors, func(i, j int) bool {
		return math.Abs(factors[i].Contribution) > math.Abs(factors[j].Contribution)
	})

	r.Probability    = round4(prob)
	r.CredibleLow90  = round4(lo)
	r.CredibleHigh90 = round4(hi)
	r.FeaturesUsed   = usedKeys
	r.TopFactors     = factors
	r.Confidence     = confidenceFor(m.w.TotalN)
	return r
}

// Weights returns the current learned state, ready to serialise.
func (m *Model) Weights() *Weights {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.w.marshalFeatures()
	return m.w
}

// FeatureWeights returns learned weights sorted by |coeff| desc.
func (m *Model) FeatureWeights() []FeatureWeight {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]FeatureWeight, 0, len(m.w.Features))
	for name, fs := range m.w.Features {
		out = append(out, FeatureWeight{
			Name:   name,
			Mean:   fs.coeff(),
			StdDev: fs.uncertainty(),
			N:      fs.N,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		return math.Abs(out[i].Mean) > math.Abs(out[j].Mean)
	})
	return out
}

// ── helpers ───────────────────────────────────────────────────────────────────

func confidenceFor(n int) Confidence {
	switch {
	case n >= 100: return ConfidenceHigh
	case n >= 20:  return ConfidenceMedium
	default:       return ConfidenceLow
	}
}

func round4(x float64) float64 { return math.Round(x*10000) / 10000 }

func anyToFloat64(v any) float64 {
	switch x := v.(type) {
	case float64: return x
	case float32: return float64(x)
	case int:     return float64(x)
	case int64:   return float64(x)
	case int32:   return float64(x)
	case int16:   return float64(x)
	case uint:    return float64(x)
	case uint64:  return float64(x)
	}
	return 0
}
