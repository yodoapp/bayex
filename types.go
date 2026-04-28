package bayex

// Features is an alias for the feature map passed to Observe and Predict.
// Values may be float64, int, bool, or string.
type Features = map[string]any

// Observation pairs a feature context with a measured outcome.
// Measured must be in [0, 1] (e.g. 0/1 for binary events, or a normalised
// continuous metric).
type Observation struct {
	Features Features
	Measured float64
}

// Weights holds the serialisable learned state of a Model.
// Use Model.Weights to export it and NewFromWeights to restore it.
type Weights struct {
	Features map[string]*featureState `json:"features"`
	TotalN   int                      `json:"total_n"`
	Bias     float64                  `json:"bias"`
}

// Result is the output of Model.Predict.
type Result struct {
	Probability    float64
	CredibleLow90  float64
	CredibleHigh90 float64
	FeaturesUsed   []string
	TopFactors     []Factor
	Confidence     Confidence
	DataPoints     int
	Warnings       []string
}

// Factor describes one feature's contribution to a prediction.
type Factor struct {
	Name         string
	Value        any
	Contribution float64
}

// FeatureWeight summarises the learned importance of one feature.
type FeatureWeight struct {
	Name   string
	Mean   float64
	StdDev float64
	N      int
}

// Confidence is a coarse signal for how reliable a prediction is.
type Confidence int

const (
	ConfidenceLow    Confidence = iota // < 20 observations
	ConfidenceMedium                   // 20–99 observations
	ConfidenceHigh                     // ≥ 100 observations
)
