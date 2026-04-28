package bayex

import (
	"encoding/json"
	"math"
	"sync"
)

// MinMaxScaler maps values to [0, 1] using a running min and max.
// It is safe for concurrent use. Serialize with json.Marshal/Unmarshal.
//
// Use FitTransform during training (updates the range and returns the scaled
// value) and Transform during prediction (read-only).
//
//	scaler := bayex.NewMinMaxScaler()
//
//	// training
//	m.Observe(bayex.Observation{
//	    Features: bayex.Features{"country": "IT"},
//	    Measured: scaler.FitTransform(revenue),
//	})
//
//	// prediction — scaler range is frozen
//	r := m.Predict(bayex.Features{"country": "IT"})
type MinMaxScaler struct {
	mu  sync.RWMutex
	min float64
	max float64
	n   int
}

// NewMinMaxScaler creates an empty MinMaxScaler ready to use.
func NewMinMaxScaler() *MinMaxScaler {
	return &MinMaxScaler{min: math.MaxFloat64, max: -math.MaxFloat64}
}

// FitTransform updates the running range with x and returns the scaled value.
// Call this during training.
func (s *MinMaxScaler) FitTransform(x float64) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if x < s.min {
		s.min = x
	}
	if x > s.max {
		s.max = x
	}
	s.n++
	return s.transform(x)
}

// Transform maps x to [0, 1] using the current range without updating it.
// Call this during prediction.
func (s *MinMaxScaler) Transform(x float64) float64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.transform(x)
}

func (s *MinMaxScaler) transform(x float64) float64 {
	if s.min == s.max {
		return 0.5
	}
	v := (x - s.min) / (s.max - s.min)
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// N returns the number of values seen so far.
func (s *MinMaxScaler) N() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.n
}

type minMaxWire struct {
	Min float64 `json:"min"`
	Max float64 `json:"max"`
	N   int     `json:"n"`
}

// MarshalJSON encodes the scaler state so it can be saved alongside the model.
func (s *MinMaxScaler) MarshalJSON() ([]byte, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return json.Marshal(minMaxWire{s.min, s.max, s.n})
}

// UnmarshalJSON restores a MinMaxScaler from JSON produced by MarshalJSON.
func (s *MinMaxScaler) UnmarshalJSON(data []byte) error {
	var w minMaxWire
	if err := json.Unmarshal(data, &w); err != nil {
		return err
	}
	s.min, s.max, s.n = w.Min, w.Max, w.N
	return nil
}

// ── StandardScaler ────────────────────────────────────────────────────────────

// StandardScaler maps values to [0, 1] using an online z-score followed by
// sigmoid. It is more robust than MinMaxScaler when the value range is
// unknown or unbounded (e.g. latency, revenue with outliers).
//
// Unlike MinMaxScaler, outliers beyond the seen range do not clip to 0/1 —
// they are compressed toward the extremes by the sigmoid.
//
//	scaler := bayex.NewStandardScaler()
//
//	m.Observe(bayex.Observation{
//	    Features: bayex.Features{"plan": "pro"},
//	    Measured: scaler.FitTransform(latencyMs),
//	})
type StandardScaler struct {
	mu   sync.RWMutex
	mean float64
	m2   float64 // Welford's sum of squared deviations
	n    int
}

// NewStandardScaler creates an empty StandardScaler.
func NewStandardScaler() *StandardScaler { return &StandardScaler{} }

// FitTransform updates the running mean and variance with x and returns the
// scaled value. Call this during training.
func (s *StandardScaler) FitTransform(x float64) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.n++
	delta := x - s.mean
	s.mean += delta / float64(s.n)
	s.m2 += delta * (x - s.mean)
	return s.transform(x)
}

// Transform maps x to [0, 1] using the current mean/std without updating them.
// Call this during prediction.
func (s *StandardScaler) Transform(x float64) float64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.transform(x)
}

func (s *StandardScaler) transform(x float64) float64 {
	if s.n < 2 {
		return 0.5
	}
	std := math.Sqrt(s.m2 / float64(s.n-1))
	if std == 0 {
		return 0.5
	}
	z := (x - s.mean) / std
	return 1 / (1 + math.Exp(-z))
}

// N returns the number of values seen so far.
func (s *StandardScaler) N() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.n
}

type standardWire struct {
	Mean float64 `json:"mean"`
	M2   float64 `json:"m2"`
	N    int     `json:"n"`
}

// MarshalJSON encodes the scaler state.
func (s *StandardScaler) MarshalJSON() ([]byte, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return json.Marshal(standardWire{s.mean, s.m2, s.n})
}

// UnmarshalJSON restores a StandardScaler from JSON produced by MarshalJSON.
func (s *StandardScaler) UnmarshalJSON(data []byte) error {
	var w standardWire
	if err := json.Unmarshal(data, &w); err != nil {
		return err
	}
	s.mean, s.m2, s.n = w.Mean, w.M2, w.N
	return nil
}
