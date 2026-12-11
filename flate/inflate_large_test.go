// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package flate

import (
	"bytes"
	"io"
	"math/rand"
	"testing"
	"time"
)

// buildLargeMixedDeflate builds 64MiB of raw data and a raw deflate stream
// interleaving fixed-Huffman blocks with stored (uncompressed) blocks. The
// stored segments keep the compressed stream close to the raw size while the
// Huffman blocks exercise the normal decode path.
func buildLargeMixedDeflate(tb testing.TB) (raw, stream []byte) {
	tb.Helper()
	const size = 64 << 20
	rng := rand.New(rand.NewSource(3))
	var out bytes.Buffer
	bw := newHuffmanBitWriter(&out)
	raw = make([]byte, 0, size)
	pos := 0
	for pos < size {
		if pos%(1<<20) < (1 << 19) {
			p := bytes.Repeat([]byte("the quick brown fox jumps over the lazy dog 0123456789 "), 2000)
			if pos+len(p) > size {
				p = p[:size-pos]
			}
			writeFixedBlock(bw, p, pos+len(p) >= size)
			raw = append(raw, p...)
			pos += len(p)
		} else {
			n := 60000
			if pos+n > size {
				n = size - pos
			}
			p := make([]byte, n)
			rng.Read(p)
			bw.writeStoredHeader(n, pos+n >= size)
			bw.writeBytes(p)
			raw = append(raw, p...)
			pos += n
		}
	}
	bw.flush()
	if bw.err != nil {
		tb.Fatal(bw.err)
	}
	return raw, out.Bytes()
}

// TestDecodeLargeMixedStream decodes a 64MiB stream containing stored blocks
// and bounds the decompression wall time. Output is written to io.Discard so
// the measurement reflects the decoder rather than output-slice growth.
func TestDecodeLargeMixedStream(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping 64MiB decode test in short mode")
	}
	raw, stream := buildLargeMixedDeflate(t)
	if len(raw) != 64<<20 {
		t.Fatalf("raw size %d, want %d", len(raw), 64<<20)
	}

	// Correctness: a full decode must match the raw input byte-for-byte.
	got, err := io.ReadAll(NewReader(bytes.NewReader(stream)))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, raw) {
		t.Fatal("decoded output does not match raw input")
	}

	// Performance: pure decompression, excluding output allocation.
	start := time.Now()
	n, err := io.Copy(io.Discard, NewReader(bytes.NewReader(stream)))
	elapsed := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	if n != int64(len(raw)) {
		t.Fatalf("decoded %d bytes, want %d", n, len(raw))
	}
	t.Logf("decoded %d bytes in %v (%.1f MB/s)", n, elapsed,
		float64(n)/elapsed.Seconds()/1e6)
	// The 220ms bound reflects uninstrumented execution; the race detector
	// slows the decoder by an order of magnitude, so skip it there.
	if !raceDetectorEnabled && elapsed > 220*time.Millisecond {
		t.Errorf("decode took %v, want <= 220ms", elapsed)
	}
}

// BenchmarkDecodeLargeMixedStream measures steady-state throughput of the
// 64MiB mixed stored/Huffman stream.
func BenchmarkDecodeLargeMixedStream(b *testing.B) {
	raw, stream := buildLargeMixedDeflate(b)
	b.SetBytes(int64(len(raw)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		n, err := io.Copy(io.Discard, NewReader(bytes.NewReader(stream)))
		if err != nil {
			b.Fatal(err)
		}
		if n != int64(len(raw)) {
			b.Fatalf("decoded %d bytes, want %d", n, len(raw))
		}
	}
}
