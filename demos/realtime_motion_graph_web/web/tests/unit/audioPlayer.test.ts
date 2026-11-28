// Tier A: AudioPlayer buffer semantics on the ScriptProcessor fallback
// path (no AudioWorklet in Node, same as a non-secure browser context).
//
// The regression this guards hardest: AudioPlayer.swap() used to
// hard-zero _spPosition, which silently overrode the
// restart_song_on_swap=false gate (whether a swap restarts from 0 is
// owned solely by useFixtureSwap's seek(0)). swap() must CLAMP the
// playhead into the new buffer, never reset it.

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AudioPlayer, SAMPLE_RATE } from "@demon/client";

// ── minimal AudioContext stub (SP fallback) ────────────────────────────

class FakeGainParam {
  value = 1.0;
  cancelScheduledValues(): void {}
  setTargetAtTime(): void {}
}

class FakeNode {
  gain = new FakeGainParam();
  onaudioprocess: ((e: unknown) => void) | null = null;
  connect(): void {}
  disconnect(): void {}
}

class FakeAudioContext {
  sampleRate = SAMPLE_RATE;
  state = "running";
  currentTime = 0;
  destination = new FakeNode();
  // audioWorklet intentionally absent -> AudioPlayer takes the
  // ScriptProcessor fallback.
  createScriptProcessor(): FakeNode {
    return new FakeNode();
  }
  createGain(): FakeNode {
    return new FakeNode();
  }
  async close(): Promise<void> {}
}

type PlayerInternals = {
  _spPosition: number;
  _spBuffer: Float32Array | null;
  _loopBandStart: number;
  _loopBandEnd: number;
};

function internals(p: AudioPlayer): PlayerInternals {
  return p as unknown as PlayerInternals;
}

function ramp(frames: number, channels = 2, offset = 0): Float32Array {
  const out = new Float32Array(frames * channels);
  for (let i = 0; i < out.length; i++) out[i] = offset + i;
  return out;
}

/** Drive one ScriptProcessor callback with `frames` of stereo silence. */
function tickSP(p: AudioPlayer, frames = 128): void {
  const node = p.node as { onaudioprocess: ((e: unknown) => void) | null };
  const L = new Float32Array(frames);
  const R = new Float32Array(frames);
  node.onaudioprocess!({
    outputBuffer: {
      length: frames,
      numberOfChannels: 2,
      getChannelData: (c: number) => (c === 0 ? L : R),
    },
  });
}

describe("AudioPlayer (ScriptProcessor fallback)", () => {
  let restoreCtx: unknown;
  let player: AudioPlayer;

  beforeEach(async () => {
    restoreCtx = (globalThis as { AudioContext?: unknown }).AudioContext;
    (globalThis as { AudioContext: unknown }).AudioContext = FakeAudioContext;
    player = new AudioPlayer();
    await player.init(ramp(1000), 2);
  });

  afterEach(() => {
    (globalThis as { AudioContext?: unknown }).AudioContext = restoreCtx;
  });

  it("initializes frameCount / channels / mirror from the buffer", () => {
    expect(player.frameCount).toBe(1000);
    expect(player.channels).toBe(2);
    expect(player.duration).toBeCloseTo(1000 / SAMPLE_RATE, 12);
    expect(player.getMirror()).toHaveLength(2000);
    expect(internals(player)._spBuffer).toHaveLength(2000);
  });

  // ── swap playhead semantics (the _spPosition regression) ────────────

  it("swap to a SHORTER buffer clamps the playhead, never resets to 0", () => {
    internals(player)._spPosition = 900;
    player.swap(ramp(300), 2);
    expect(player.frameCount).toBe(300);
    expect(internals(player)._spPosition).toBe(299); // clamped, NOT 0
  });

  it("swap to a LONGER buffer preserves the playhead phase", () => {
    internals(player)._spPosition = 500;
    player.swap(ramp(5000), 2);
    expect(internals(player)._spPosition).toBe(500);
  });

  it("swap bumps swapCount exactly once per swap", () => {
    expect(player.swapCount).toBe(0);
    player.swap(ramp(500), 2);
    player.swap(ramp(400), 2);
    expect(player.swapCount).toBe(2);
  });

  it("patch / addDelta must NOT bump swapCount (epoch is swap-only)", () => {
    // swapCount doubles as the source-buffer epoch the slice listener
    // compares against; bumping it on ordinary writes drops in-flight
    // slices (the seam wrap-decode desync bug).
    player.patch(0, ramp(10));
    player.addDelta(0, ramp(10));
    expect(player.swapCount).toBe(0);
  });

  // ── buffer writes ────────────────────────────────────────────────────

  it("patch overwrites; addDelta accumulates (mirror + SP buffer)", () => {
    const audio = new Float32Array([1, 2, 3, 4]); // 2 frames stereo
    player.patch(10, audio);
    let m = player.getMirror()!;
    expect(Array.from(m.subarray(20, 24))).toEqual([1, 2, 3, 4]);

    player.addDelta(10, new Float32Array([0.5, 0.5, 0.5, 0.5]));
    m = player.getMirror()!;
    expect(Array.from(m.subarray(20, 24))).toEqual([1.5, 2.5, 3.5, 4.5]);

    const sp = internals(player)._spBuffer!;
    expect(Array.from(sp.subarray(20, 24))).toEqual([1.5, 2.5, 3.5, 4.5]);
  });

  it("clamps writes that run past the end of the buffer", () => {
    const audio = new Float32Array(20).fill(7); // 10 frames
    player.patch(995, audio); // only 5 frames fit
    const m = player.getMirror()!;
    expect(Array.from(m.subarray(1990, 2000))).toEqual(
      new Array(10).fill(7),
    );
    expect(m).toHaveLength(2000); // no growth, no throw
  });

  it("ignores writes starting wholly past the end", () => {
    const before = player.getMirror()!.slice();
    player.patch(2000, new Float32Array([9, 9]));
    expect(Array.from(player.getMirror()!)).toEqual(Array.from(before));
  });

  it("notifies mirror listeners: swap fires sync, patch/addDelta coalesce", () => {
    // Slice writes (patch/addDelta) can't afford a synchronous listener fire
    // each — they land at slice rate on the hot path — so they schedule a
    // single trailing-throttled notify (~100 ms). swap() is rare and still
    // fires synchronously.
    vi.useFakeTimers();
    try {
      let fired = 0;
      const off = player.onMirrorChange(() => fired++);
      player.patch(0, ramp(4));
      player.addDelta(0, ramp(4));
      player.swap(ramp(100), 2);
      // Only the synchronous swap fire has landed; patch + addDelta are
      // coalesced behind one pending timer.
      expect(fired).toBe(1);
      vi.advanceTimersByTime(100);
      // The single coalesced patch/addDelta notify lands (two writes, one
      // fire), so two total.
      expect(fired).toBe(2);
      off();
      player.patch(0, ramp(4));
      vi.advanceTimersByTime(100);
      // Listener removed — the scheduled notify still fires its timer but
      // hits an empty listener set.
      expect(fired).toBe(2);
    } finally {
      vi.useRealTimers();
    }
  });

  // ── seek ─────────────────────────────────────────────────────────────

  it("seek clamps into the buffer", () => {
    player.seek(1e9);
    expect(internals(player)._spPosition).toBe(999);
    expect(player.positionSec).toBeCloseTo(999 / SAMPLE_RATE, 12);
    player.seek(-5);
    expect(internals(player)._spPosition).toBe(0);
    expect(player.positionSec).toBe(0);
  });

  it("swap can change the channel count", () => {
    player.swap(ramp(600, 1), 1);
    expect(player.channels).toBe(1);
    expect(player.frameCount).toBe(600);
  });

  // ── loop band (SP fallback) ──────────────────────────────────────────
  // Regression: setLoopBand used to postMessage to the worklet only, so
  // on the ScriptProcessor path (non-secure contexts — plain HTTP to a
  // LAN IP) the call was a silent no-op. The UI armed the region but
  // playback ran past the band end. The main-thread `_loopBand*` mirror
  // + SP wrap path must honour the band the same way the worklet does.

  it("setLoopBand arms the SP wrap region and snaps an out-of-band playhead", () => {
    // Need a buffer long enough that a 100 ms band fits (the default
    // 1000-frame fixture is only ~21 ms).
    player.swap(ramp(SAMPLE_RATE), 2); // 1 s
    internals(player)._spPosition = 900;
    player.setLoopBand(0.1, 0.2); // ~4800..9600 frames at 48 kHz
    const start = Math.round(0.1 * SAMPLE_RATE);
    const end = Math.round(0.2 * SAMPLE_RATE);
    expect(internals(player)._loopBandStart).toBe(start);
    expect(internals(player)._loopBandEnd).toBe(end);
    // Was at 900, before the band → snapped to start.
    expect(internals(player)._spPosition).toBe(start);
  });

  it("SP playback wraps at the band end instead of running past it", () => {
    player.swap(ramp(SAMPLE_RATE), 2);
    const start = Math.round(0.1 * SAMPLE_RATE);
    const end = Math.round(0.2 * SAMPLE_RATE);
    player.setLoopBand(0.1, 0.2);
    // Park just before the band end so one 128-frame tick must wrap.
    internals(player)._spPosition = end - 10;
    tickSP(player, 128);
    const pos = internals(player)._spPosition;
    // Must land back inside the band, never past end or at full-buffer.
    expect(pos).toBeGreaterThanOrEqual(start);
    expect(pos).toBeLessThan(end);
    // And well short of the old "ran past the band" failure mode.
    expect(pos).toBeLessThan(end + 128);
  });

  it("clearLoopBand restores full-buffer wrap on the SP path", () => {
    player.swap(ramp(SAMPLE_RATE), 2);
    player.setLoopBand(0.1, 0.2);
    player.clearLoopBand();
    expect(internals(player)._loopBandStart).toBe(-1);
    expect(internals(player)._loopBandEnd).toBe(-1);
    // With no band and loop on, a tick near the buffer end wraps via the
    // seam (lands near regionStart+seam, then advances the rest of the
    // block) — never stays at the end.
    internals(player)._spPosition = player.frameCount - 10;
    tickSP(player, 128);
    expect(internals(player)._spPosition).toBeLessThan(SAMPLE_RATE * 0.05 + 128);
  });
});
