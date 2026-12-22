/** The leaky-integrate-and-fire network of backend/eternalfly/lif.py, propagating only the
 * synapses of neurons that spiked instead of multiplying the whole matrix each step. */
import type { Connectome } from "./bundle.ts";

export class LifNetwork {
  readonly externalInput: Float32Array;
  /** Indices of the neurons that spiked in the last step (the first spikeCount entries). */
  readonly spiked: Uint32Array;
  spikeCount = 0;
  /** 1 for every neuron that spiked in the last step. */
  readonly spikes: Uint8Array;
  private readonly connectome: Connectome;
  private readonly potential: Float32Array;
  private readonly refractory: Float32Array;
  private readonly synapticInput: Float32Array;

  constructor(connectome: Connectome) {
    const { neuronCount } = connectome.config;
    this.connectome = connectome;
    this.externalInput = new Float32Array(neuronCount);
    this.potential = new Float32Array(neuronCount);
    this.refractory = new Float32Array(neuronCount);
    this.synapticInput = new Float32Array(neuronCount);
    this.spiked = new Uint32Array(neuronCount);
    this.spikes = new Uint8Array(neuronCount);
  }

  /** Advances one time step, driven by externalInput and the previous step's spikes. */
  step(): void {
    this.propagateSpikes();
    this.integrate();
  }

  private propagateSpikes(): void {
    const { columnStarts, targets, weights, config } = this.connectome;
    const input = this.synapticInput;
    input.fill(0);
    for (let spike = 0; spike < this.spikeCount; spike++) {
      const source = this.spiked[spike];
      for (let entry = columnStarts[source]; entry < columnStarts[source + 1]; entry++) {
        input[targets[entry]] += weights[entry] * config.weightScale;
      }
    }
  }

  private integrate(): void {
    const { membraneTimeConstantMs, dtMs, spikeThreshold, resetPotential, refractoryPeriodMs } = this.connectome.config;
    const decay = dtMs / membraneTimeConstantMs;
    const { potential, refractory, synapticInput, externalInput, spiked, spikes } = this;
    let count = 0;
    for (let neuron = 0; neuron < potential.length; neuron++) {
      spikes[neuron] = 0;
      if (refractory[neuron] > 0) {
        potential[neuron] = resetPotential;
        refractory[neuron] = Math.max(0, refractory[neuron] - dtMs);
        continue;
      }
      const totalInput = synapticInput[neuron] + externalInput[neuron];
      potential[neuron] += decay * (totalInput - potential[neuron]);
      if (potential[neuron] >= spikeThreshold) {
        potential[neuron] = resetPotential;
        refractory[neuron] = refractoryPeriodMs;
        spikes[neuron] = 1;
        spiked[count++] = neuron;
      }
    }
    this.spikeCount = count;
  }
}
