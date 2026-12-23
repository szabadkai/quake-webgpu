// Streams Quake 1's 16-bit stereo PCM ring buffer into Web Audio cleanly

export interface QuakeAudioModule {
  HEAP16: Int16Array;
  _q_snd_get_buffer_ptr(): number;
  _q_snd_get_ring_frames(): number;
  _q_snd_get_speed(): number;
  _q_snd_pull_frames(): number;
  _q_snd_get_chunk_start(): number;
}

export class QuakeAudioDriver {
  private ctx: AudioContext | null = null;
  private gain: GainNode | null = null;
  private nextPlayTime = 0;
  private muted = false;

  unlock(): void {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.gain = this.ctx.createGain();
      this.gain.gain.value = this.muted ? 0 : 0.75;
      this.gain.connect(this.ctx.destination);
      this.nextPlayTime = this.ctx.currentTime + 0.05;
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
  }

  setMuted(m: boolean): void {
    this.muted = m;
    if (this.gain) {
      this.gain.gain.value = m ? 0 : 0.75;
    }
  }

  isMuted(): boolean {
    return this.muted;
  }

  pump(mod: QuakeAudioModule): void {
    const frames = mod._q_snd_pull_frames();
    if (frames === 0 || !this.ctx || !this.gain || this.ctx.state !== 'running') {
      return;
    }

    const speed = mod._q_snd_get_speed();
    const ringFrames = mod._q_snd_get_ring_frames();
    const startFrame = mod._q_snd_get_chunk_start();
    const bufPtr = mod._q_snd_get_buffer_ptr();
    const i16 = mod.HEAP16;
    const baseIdx = bufPtr >> 1;

    const audioBuf = this.ctx.createBuffer(2, frames, speed);
    const left = audioBuf.getChannelData(0);
    const right = audioBuf.getChannelData(1);

    const inv = 1.0 / 32768.0;
    for (let i = 0; i < frames; i++) {
      const rf = (startFrame + i) % ringFrames;
      const idx = baseIdx + rf * 2;
      left[i] = i16[idx] * inv;
      right[i] = i16[idx + 1] * inv;
    }

    const src = this.ctx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(this.gain);

    const now = this.ctx.currentTime;
    if (this.nextPlayTime < now || this.nextPlayTime > now + 0.25) {
      this.nextPlayTime = now + 0.03;
    }
    src.start(this.nextPlayTime);
    this.nextPlayTime += frames / speed;
  }
}
