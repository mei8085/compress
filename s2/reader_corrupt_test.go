package s2

import (
	"bytes"
	"errors"
	"io"
	"testing"
)

// frameChunk builds a 4-byte chunk header (type + little-endian length).
func frameChunk(chunkType byte, n int) []byte {
	return []byte{
		chunkType,
		byte(n),
		byte(n >> 8),
		byte(n >> 16),
	}
}

// compressedChunk wraps an S2 block-encoded payload with a checksum.
func compressedChunk(payload, checksum []byte) []byte {
	body := append(append([]byte{}, checksum...), payload...)
	out := frameChunk(chunkTypeCompressedData, len(body))
	return append(out, body...)
}

// uncompressedChunk wraps raw data with a checksum.
func uncompressedChunk(data, checksum []byte) []byte {
	body := append(append([]byte{}, checksum...), data...)
	out := frameChunk(chunkTypeUncompressedData, len(body))
	return append(out, body...)
}

// checksumLE returns the little-endian framing checksum of data.
func checksumLE(data []byte) []byte {
	c := crc(data)
	return []byte{byte(c), byte(c >> 8), byte(c >> 16), byte(c >> 24)}
}

// readErr consumes the whole stream with Read and returns its error.
func readErr(stream []byte) error {
	r := NewReader(bytes.NewReader(stream))
	_, err := io.ReadAll(r)
	return err
}

// skipErr skips n bytes of decompressed output and returns its error.
func skipErr(stream []byte, n int64) error {
	r := NewReader(bytes.NewReader(stream))
	return r.Skip(n)
}

// concurrentErr decodes the whole stream with DecodeConcurrent and returns its error.
func concurrentErr(stream []byte) error {
	r := NewReader(bytes.NewReader(stream))
	_, err := r.DecodeConcurrent(io.Discard, 4)
	return err
}

// TestSkipCorruptBlockRejected makes sure a block that fails decoding is
// rejected by Skip as well, instead of being silently accepted.
func TestSkipCorruptBlockRejected(t *testing.T) {
	// A valid block is encoded, then its payload is truncated mid-stream.
	block := bytes.Repeat([]byte("abcdefghij"), 4096)
	encoded := Encode(nil, block)
	truncated := encoded[:len(encoded)-7]
	stream := []byte(magicChunk)
	stream = append(stream, compressedChunk(truncated, make([]byte, 4))...)

	readE := readErr(stream)
	skipE := skipErr(stream, int64(len(block)))
	concE := concurrentErr(stream)
	if readE == nil || skipE == nil || concE == nil {
		t.Fatalf("all paths must reject a corrupt block: read=%v skip=%v concurrent=%v", readE, skipE, concE)
	}
	t.Logf("errors as expected: read=%v skip=%v concurrent=%v", readE, skipE, concE)

	// The error must be sticky on the reader after a failed Skip.
	r := NewReader(bytes.NewReader(stream))
	if err := r.Skip(1 << 30); err == nil {
		t.Fatal("expected Skip error")
	}
	if _, err := r.Read(make([]byte, 16)); err == nil {
		t.Fatal("expected subsequent Read to fail after a corrupt skip")
	}
}

// TestSkipCRCMismatchRejected verifies checksum mismatches are detected on
// both compressed and uncompressed chunks, whether read or skipped, and
// that Skip returns the same ErrCRC as Read.
func TestSkipCRCMismatchRejected(t *testing.T) {
	block := bytes.Repeat([]byte("0123456789"), 2048)

	t.Run("compressed", func(t *testing.T) {
		encoded := Encode(nil, block)
		stream := []byte(magicChunk)
		stream = append(stream, compressedChunk(encoded, []byte{0xde, 0xad, 0xbe, 0xef})...)

		if err := readErr(stream); !errors.Is(err, ErrCRC) {
			t.Errorf("read: got %v, want ErrCRC", err)
		}
		if err := skipErr(stream, int64(len(block))); !errors.Is(err, ErrCRC) {
			t.Errorf("skip: got %v, want ErrCRC", err)
		}
		if err := concurrentErr(stream); !errors.Is(err, ErrCRC) {
			t.Errorf("concurrent: got %v, want ErrCRC", err)
		}
	})

	t.Run("uncompressed", func(t *testing.T) {
		stream := []byte(magicChunk)
		stream = append(stream, uncompressedChunk(block, []byte{0xde, 0xad, 0xbe, 0xef})...)

		if err := readErr(stream); !errors.Is(err, ErrCRC) {
			t.Errorf("read: got %v, want ErrCRC", err)
		}
		if err := skipErr(stream, int64(len(block))); !errors.Is(err, ErrCRC) {
			t.Errorf("skip: got %v, want ErrCRC", err)
		}
	})

	t.Run("uncompressed-partial-skip", func(t *testing.T) {
		// Destination lands inside the bad block: it must still be validated.
		stream := []byte(magicChunk)
		stream = append(stream, uncompressedChunk(block, []byte{0xde, 0xad, 0xbe, 0xef})...)
		r := NewReader(bytes.NewReader(stream))
		if err := r.Skip(1); !errors.Is(err, ErrCRC) {
			t.Fatalf("got %v, want ErrCRC", err)
		}
	})

	t.Run("ignoreCRC", func(t *testing.T) {
		encoded := Encode(nil, block)
		stream := []byte(magicChunk)
		stream = append(stream, compressedChunk(encoded, []byte{0xde, 0xad, 0xbe, 0xef})...)

		r := NewReader(bytes.NewReader(stream), ReaderIgnoreCRC())
		if err := r.Skip(int64(len(block))); err != nil {
			t.Fatalf("Skip with ignored CRC: got %v, want nil", err)
		}
	})
}

// TestSnappyFrameBlockConstraints checks that Snappy-framed streams enforce
// the 64KiB block limit on every consumption path, while the same payload is
// legal in an S2 stream.
func TestSnappyFrameBlockConstraints(t *testing.T) {
	big := bytes.Repeat([]byte("snappy-frame-limit-data-"), 4000) // > 64KiB
	if len(big) <= maxSnappyBlockSize {
		t.Fatalf("test data too small: %d", len(big))
	}

	t.Run("compressed-oversize", func(t *testing.T) {
		encoded := Encode(nil, big)
		body := append(append([]byte{}, checksumLE(big)...), encoded...)
		chunk := append(frameChunk(chunkTypeCompressedData, len(body)), body...)

		snappyStream := append([]byte(magicChunkSnappy), chunk...)
		s2Stream := append([]byte(magicChunk), chunk...)

		if err := readErr(snappyStream); err == nil {
			t.Errorf("read: Snappy frame accepted a %d byte compressed block", len(big))
		}
		if err := skipErr(snappyStream, int64(len(big))); err == nil {
			t.Errorf("skip: Snappy frame accepted a %d byte compressed block", len(big))
		}
		if err := concurrentErr(snappyStream); err == nil {
			t.Errorf("concurrent: Snappy frame accepted a %d byte compressed block", len(big))
		}
		if err := readErr(s2Stream); err != nil {
			t.Errorf("read: S2 frame rejected a legal block: %v", err)
		}
		if err := skipErr(s2Stream, int64(len(big))); err != nil {
			t.Errorf("skip: S2 frame rejected a legal block: %v", err)
		}
		if err := concurrentErr(s2Stream); err != nil {
			t.Errorf("concurrent: S2 frame rejected a legal block: %v", err)
		}
	})

	t.Run("uncompressed-oversize", func(t *testing.T) {
		checksum := checksumLE(big)
		chunk := uncompressedChunk(big, checksum)

		snappyStream := append([]byte(magicChunkSnappy), chunk...)
		s2Stream := append([]byte(magicChunk), chunk...)

		if err := readErr(snappyStream); err == nil {
			t.Errorf("read: Snappy frame accepted a %d byte uncompressed block", len(big))
		}
		if err := skipErr(snappyStream, int64(len(big))); err == nil {
			t.Errorf("skip: Snappy frame accepted a %d byte uncompressed block", len(big))
		}
		// S2 stream: the same block is legal and checksums correctly.
		if err := readErr(s2Stream); err != nil {
			t.Errorf("read: S2 frame rejected a legal block: %v", err)
		}
		if err := skipErr(s2Stream, int64(len(big))); err != nil {
			t.Errorf("skip: S2 frame rejected a legal block: %v", err)
		}
	})
}

// TestResetClearsFrameType ensures a reused reader does not keep applying
// the previous stream's block constraints.
func TestResetClearsFrameType(t *testing.T) {
	big := bytes.Repeat([]byte("reset-frame-type-data-"), 4000) // > 64KiB
	encoded := Encode(nil, big)
	body := append(append([]byte{}, checksumLE(big)...), encoded...)
	bigChunk := append(frameChunk(chunkTypeCompressedData, len(body)), body...)

	// A legal small Snappy-framed stream.
	small := bytes.Repeat([]byte("abcd"), 256)
	var smallBuf bytes.Buffer
	w := NewWriter(&smallBuf, WriterSnappyCompat())
	if _, err := w.Write(small); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	// First consume the Snappy stream, which sets snappyFrame=true.
	r := NewReader(nil)
	r.Reset(bytes.NewReader(smallBuf.Bytes()))
	got, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("snappy stream: %v", err)
	}
	if !bytes.Equal(got, small) {
		t.Fatal("snappy stream content mismatch")
	}

	// Reuse the reader on another Snappy-magic stream, this time carrying a
	// > 64KiB block. With a stale snappyFrame=false the reader would accept
	// it; Reset must have cleared the old frame type and the new stream
	// identifier must re-establish the Snappy 64KiB constraint.
	oversizeSnappy := append([]byte(magicChunkSnappy), bigChunk...)
	r.Reset(bytes.NewReader(oversizeSnappy))
	if err := r.Skip(int64(len(big))); err == nil {
		t.Fatal("Snappy-framed oversize block accepted after Reset")
	}

	// A legal Snappy stream still works after a failed stream and Reset.
	r.Reset(bytes.NewReader(smallBuf.Bytes()))
	got, err = io.ReadAll(r)
	if err != nil {
		t.Fatalf("snappy stream after second Reset: %v", err)
	}
	if !bytes.Equal(got, small) {
		t.Fatal("snappy stream content mismatch after Reset")
	}

	// And an S2-magic stream containing the same big block is accepted,
	// proving the S2 constraint (4MiB, not 64KiB) is restored by its magic.
	legalS2 := append([]byte(magicChunk), bigChunk...)
	r.Reset(bytes.NewReader(legalS2))
	if err := r.Skip(int64(len(big))); err != nil {
		t.Fatalf("S2-framed legal block rejected after Reset: %v", err)
	}
}

// TestSkipValidStreamRoundtrip ensures ordinary streams still skip correctly
// and remaining content reads back identically.
func TestSkipValidStreamRoundtrip(t *testing.T) {
	blocks := [][]byte{
		bytes.Repeat([]byte("first-block-"), 1000),
		bytes.Repeat([]byte("second-block-"), 2000),
		bytes.Repeat([]byte("third-block-"), 3000),
	}
	var input bytes.Buffer
	for _, b := range blocks {
		input.Write(b)
	}
	var framed bytes.Buffer
	w := NewWriter(&framed)
	if _, err := w.Write(input.Bytes()); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	skip := len(blocks[0]) + len(blocks[1]) + 17
	r := NewReader(bytes.NewReader(framed.Bytes()))
	if err := r.Skip(int64(skip)); err != nil {
		t.Fatalf("Skip: %v", err)
	}
	rest, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("Read after Skip: %v", err)
	}
	want := input.Bytes()[skip:]
	if !bytes.Equal(rest, want) {
		t.Fatalf("content after skip mismatch: got %d bytes, want %d", len(rest), len(want))
	}
}
