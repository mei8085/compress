// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package flate

import (
	"bytes"
	"io"
	"math/rand"
	"testing"
)

// fixedCode returns the LSB-first bit pattern that huffmanBitWriter.writeBits
// expects for a symbol in the RFC 1951 fixed Huffman code.
func fixedCode(sym uint32) (bits uint32, n uint) {
	switch {
	case sym < 144:
		bits, n = 0x30+sym, 8
	case sym < 256:
		bits, n = 0x190+sym, 9
	case sym < 280:
		bits, n = sym-256, 7
	default:
		bits, n = 0xC0+sym-280, 8
	}
	// Canonical codes are MSB-first values; writeBits emits LSB first.
	var r uint32
	for i := uint(0); i < n; i++ {
		r |= ((bits >> (n - 1 - i)) & 1) << i
	}
	return r, n
}

// writeFixedBlock writes one fixed-Huffman block containing data to bw.
func writeFixedBlock(bw *huffmanBitWriter, data []byte, final bool) {
	bw.writeFixedHeader(final)
	for _, c := range data {
		code, n := fixedCode(uint32(c))
		bw.writeBits(int32(code), uint8(n))
	}
	bw.writeBits(0, 7) // end-of-block marker, symbol 256
}

// buildMixedDeflate builds a raw deflate stream that interleaves fixed
// Huffman blocks and stored (uncompressed) blocks, returning both the raw
// input and its compressed form. Stored blocks are entered from a
// non-byte-aligned position, so the stored header's byte alignment is
// exercised.
func buildMixedDeflate(t *testing.T, blockSize int) (raw, stream []byte) {
	t.Helper()
	var out bytes.Buffer
	bw := newHuffmanBitWriter(&out)
	rng := rand.New(rand.NewSource(42))
	total := blockSize * 4
	raw = make([]byte, 0, total)
	blocks := make([][]byte, 4)
	for i := range blocks {
		blocks[i] = make([]byte, blockSize)
		if i%2 == 0 {
			// Repetitive text compresses well into a Huffman block.
			p := []byte("the quick brown fox jumps over the lazy dog 0123456789 ")
			for j := range blocks[i] {
				blocks[i][j] = p[j%len(p)]
			}
		} else {
			// Incompressible data goes into a stored block.
			rng.Read(blocks[i])
		}
		raw = append(raw, blocks[i]...)
	}
	for i, blk := range blocks {
		final := i == len(blocks)-1
		if i%2 == 0 {
			writeFixedBlock(bw, blk, final)
		} else {
			bw.writeStoredHeader(len(blk), final)
			bw.writeBytes(blk)
		}
	}
	bw.flush()
	if bw.err != nil {
		t.Fatal(bw.err)
	}
	return raw, out.Bytes()
}

// checkpointRecorder collects a copy of every checkpoint emitted through
// WithEobCallback. The window must be copied because the decoder reuses its
// backing array between callbacks.
type checkpointRecorder struct {
	cps []InflateCheckpoint
}

func newCheckpointRecorder(t *testing.T) *checkpointRecorder {
	return &checkpointRecorder{}
}

func (r *checkpointRecorder) cb(cp InflateCheckpoint) {
	cp.Window = append([]byte(nil), cp.Window...)
	r.cps = append(r.cps, cp)
}

// TestInflateCheckpointInvalid rejects structurally invalid checkpoints
// without panicking. Checkpoints may arrive from another process, so every
// field that drives a shift or slice operation must be bounded.
func TestInflateCheckpointInvalid(t *testing.T) {
	stream := []byte{0x03, 0x00} // valid empty final fixed block
	bad := []InflateCheckpoint{
		{BitOffset: 8},
		{BitOffset: 255},
		{CompressedOffset: -1},
		{UncompressedOffset: -1},
		{Window: make([]byte, maxMatchOffset+1)},
		{UncompressedOffset: 3, Window: make([]byte, 4)},
		{Final: true, BitOffset: 1},
		{Final: true, BitOffset: 7},
	}
	for i, cp := range bad {
		// Via the constructor option.
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("case %d WithResumeFrom panicked: %v", i, r)
				}
			}()
			r := NewReaderOpts(bytes.NewReader(stream), WithResumeFrom(cp))
			if _, err := io.ReadAll(r); err == nil {
				t.Fatalf("case %d WithResumeFrom: invalid checkpoint accepted", i)
			}
		}()

		// Via ResetCP on an existing decoder; the decoder must stay usable.
		dec := NewReader(bytes.NewReader(stream))
		rcp, ok := dec.(interface {
			ResetCP(io.Reader, InflateCheckpoint) error
		})
		if !ok {
			t.Fatal("reader does not implement ResetCP")
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("case %d ResetCP panicked: %v", i, r)
				}
			}()
			if err := rcp.ResetCP(bytes.NewReader(stream), cp); err == nil {
				t.Fatalf("case %d ResetCP: invalid checkpoint accepted", i)
			}
		}()
		// The decoder must still decode a valid stream after the rejected CP.
		if err := dec.(Resetter).Reset(bytes.NewReader(stream), nil); err != nil {
			t.Fatal(err)
		}
		if b, err := io.ReadAll(dec); err != nil || len(b) != 0 {
			t.Fatalf("case %d: decoder unusable after rejected ResetCP: %v %d", i, err, len(b))
		}
	}
}

// TestInflateCheckpointFinalResume verifies that resuming from the checkpoint
// taken at the end of the final block ends the stream cleanly instead of
// reading past the end of the input.
func TestInflateCheckpointFinalResume(t *testing.T) {
	raw, stream := buildMixedDeflate(t, 2048)

	rec := newCheckpointRecorder(t)
	if _, err := io.ReadAll(NewReaderOpts(bytes.NewReader(stream), WithEobCallback(rec.cb))); err != nil {
		t.Fatal(err)
	}
	var final *InflateCheckpoint
	for i := range rec.cps {
		if rec.cps[i].Final {
			final = &rec.cps[i]
		}
	}
	if final == nil {
		t.Fatal("no final checkpoint emitted")
	}
	if final.BitOffset != 0 {
		t.Fatalf("final checkpoint must be byte aligned, got BitOffset=%d", final.BitOffset)
	}
	if final.UncompressedOffset != int64(len(raw)) {
		t.Fatalf("final UncompressedOffset=%d, want %d", final.UncompressedOffset, len(raw))
	}

	// Resume with the input sliced exactly at the checkpoint offset: there are
	// no bytes left to read, and the reader must return EOF, not an error.
	got, err := io.ReadAll(NewReaderOpts(
		bytes.NewReader(stream[final.CompressedOffset:]), WithResumeFrom(*final)))
	if err != nil {
		t.Fatalf("resume from final checkpoint: %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("resume from final checkpoint produced %d unexpected bytes", len(got))
	}

	// The same via ResetCP.
	dec := NewReader(nil)
	if err := dec.(interface {
		ResetCP(io.Reader, InflateCheckpoint) error
	}).ResetCP(bytes.NewReader(stream[final.CompressedOffset:]), *final); err != nil {
		t.Fatalf("ResetCP final: %v", err)
	}
	if b, err := io.ReadAll(dec); err != nil || len(b) != 0 {
		t.Fatalf("ResetCP final resume: err=%v bytes=%d", err, len(b))
	}
}

// TestInflateCheckpointResumeStored verifies resuming at every block boundary
// of a stream containing stored blocks produces output identical to a
// continuous decompression from the same point onward.
func TestInflateCheckpointResumeStored(t *testing.T) {
	raw, stream := buildMixedDeflate(t, 4096)

	rec := newCheckpointRecorder(t)
	all, err := io.ReadAll(NewReaderOpts(bytes.NewReader(stream), WithEobCallback(rec.cb)))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(all, raw) {
		t.Fatal("continuous decode mismatch")
	}
	if len(rec.cps) < 2 {
		t.Fatalf("expected multiple checkpoints, got %d", len(rec.cps))
	}
	for i, cp := range rec.cps {
		got, err := io.ReadAll(NewReaderOpts(
			bytes.NewReader(stream[cp.CompressedOffset:]), WithResumeFrom(cp)))
		if err != nil {
			t.Errorf("checkpoint %d (final=%v comp=%d bit=%d): %v",
				i, cp.Final, cp.CompressedOffset, cp.BitOffset, err)
			continue
		}
		want := raw[cp.UncompressedOffset:]
		if !bytes.Equal(got, want) {
			t.Errorf("checkpoint %d: got %d bytes, want %d", i, len(got), len(want))
		}
	}
}

// TestInflateCheckpointMonotonic checks emitted offsets never regress and a
// non-zero BitOffset is actually exercised.
func TestInflateCheckpointMonotonic(t *testing.T) {
	raw := make([]byte, 0, 128<<10)
	for range 2000 {
		raw = append(raw, "the quick brown fox jumps over the lazy dog "...)
	}
	var compressed bytes.Buffer
	w, err := NewWriter(&compressed, DefaultCompression)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(raw); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	rec := newCheckpointRecorder(t)
	if _, err := io.ReadAll(NewReaderOpts(bytes.NewReader(compressed.Bytes()), WithEobCallback(rec.cb))); err != nil {
		t.Fatal(err)
	}
	sawBitOffset := false
	for i, cp := range rec.cps {
		if cp.BitOffset != 0 {
			sawBitOffset = true
		}
		if i == 0 {
			continue
		}
		prev := rec.cps[i-1]
		if cp.UncompressedOffset < prev.UncompressedOffset {
			t.Errorf("UncompressedOffset regressed at %d", i)
		}
		curBits := cp.CompressedOffset*8 + int64(cp.BitOffset)
		prevBits := prev.CompressedOffset*8 + int64(prev.BitOffset)
		if curBits < prevBits {
			t.Errorf("compressed bit position regressed at %d", i)
		}
	}
	if !sawBitOffset {
		t.Error("no sub-byte checkpoint observed; BitOffset path untested")
	}
}

// TestDecoderReuseBadStream ensures a corrupted stream is rejected on every
// reuse of the same decoder and that a valid stream following a corrupted one
// still decodes correctly.
func TestDecoderReuseBadStream(t *testing.T) {
	// First byte selects the reserved block type 3.
	bad := []byte{0x06, 0x00, 0x00, 0x00, 0x00}
	good := []byte{0x03, 0x00}
	goodText := []byte("hello, world")
	var goodBuf bytes.Buffer
	w, _ := NewWriter(&goodBuf, BestSpeed)
	if _, err := w.Write(goodText); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	dec := NewReader(nil)
	rs := dec.(Resetter)
	for i := 0; i < 10; i++ {
		if err := rs.Reset(bytes.NewReader(bad), nil); err != nil {
			t.Fatal(err)
		}
		if b, err := io.ReadAll(dec); err == nil {
			t.Fatalf("iteration %d: corrupt stream accepted, got %q", i, b)
		}

		if err := rs.Reset(bytes.NewReader(good), nil); err != nil {
			t.Fatal(err)
		}
		if b, err := io.ReadAll(dec); err != nil || len(b) != 0 {
			t.Fatalf("iteration %d: empty stream failed: %v %q", i, err, b)
		}

		if err := rs.Reset(bytes.NewReader(goodBuf.Bytes()), nil); err != nil {
			t.Fatal(err)
		}
		if b, err := io.ReadAll(dec); err != nil || !bytes.Equal(b, goodText) {
			t.Fatalf("iteration %d: text stream failed: %v %q", i, err, b)
		}
	}
}

// TestDecoderReuseRandomDifferential compares the behavior of a repeatedly
// reset decoder against fresh decoders over thousands of random inputs. Any
// leaked state would make their outputs or errors diverge.
func TestDecoderReuseRandomDifferential(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	dec := NewReader(nil)
	rs := dec.(Resetter)
	for i := 0; i < 2000; i++ {
		in := make([]byte, rng.Intn(50))
		rng.Read(in)
		if len(in) > 0 && rng.Intn(5) == 0 {
			in[0] |= 0x06 // often force the reserved block type
		}
		if err := rs.Reset(bytes.NewReader(in), nil); err != nil {
			t.Fatal(err)
		}
		got, gerr := io.ReadAll(dec)

		fresh := NewReader(bytes.NewReader(in))
		want, werr := io.ReadAll(fresh)
		if (gerr == nil) != (werr == nil) {
			t.Fatalf("iter %d in=% x: error mismatch reused=%v fresh=%v", i, in, gerr, werr)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("iter %d in=% x: output mismatch reused=%d fresh=%d", i, in, len(got), len(want))
		}
	}
}

// TestInflateCheckpointResetCPReuse verifies ResetCP followed by a plain Reset
// leaves no checkpoint residue in the decoder.
func TestInflateCheckpointResetCPReuse(t *testing.T) {
	raw, stream := buildMixedDeflate(t, 1024)
	rec := newCheckpointRecorder(t)
	if _, err := io.ReadAll(NewReaderOpts(bytes.NewReader(stream), WithEobCallback(rec.cb))); err != nil {
		t.Fatal(err)
	}
	cp := rec.cps[0]

	dec := NewReader(nil)
	if err := dec.(interface {
		ResetCP(io.Reader, InflateCheckpoint) error
	}).ResetCP(bytes.NewReader(stream[cp.CompressedOffset:]), cp); err != nil {
		t.Fatal(err)
	}
	if b, err := io.ReadAll(dec); err != nil || !bytes.Equal(b, raw[cp.UncompressedOffset:]) {
		t.Fatalf("ResetCP decode: err=%v len=%d", err, len(b))
	}

	// A plain Reset must drop the checkpoint and decode a fresh stream.
	if err := dec.(Resetter).Reset(bytes.NewReader([]byte{0x03, 0x00}), nil); err != nil {
		t.Fatal(err)
	}
	if b, err := io.ReadAll(dec); err != nil || len(b) != 0 {
		t.Fatalf("decode after Reset: err=%v bytes=%d", err, len(b))
	}
}
