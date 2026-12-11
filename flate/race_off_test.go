// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !race

package flate

// raceDetectorEnabled reports whether the test binary was built with the
// race detector. Timing assertions are disabled in that configuration because
// instrumentation slows execution by an order of magnitude.
const raceDetectorEnabled = false
