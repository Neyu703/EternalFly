/** Fixed-window moving average with a running sum, as in the backend's emotion_decoder. */
export class RollingAverage {
  private readonly window: Float64Array;
  private count = 0;
  private next = 0;
  private sum = 0;

  constructor(windowSize: number) {
    this.window = new Float64Array(windowSize);
  }

  update(value: number): number {
    if (this.count === this.window.length) this.sum -= this.window[this.next];
    else this.count++;
    this.window[this.next] = value;
    this.next = (this.next + 1) % this.window.length;
    this.sum += value;
    return this.sum / this.count;
  }
}
