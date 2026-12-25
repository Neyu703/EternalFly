/** Discrete-time leaky-integrate-and-fire network, propagating only the synapses of neurons
 * that spiked. */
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
    const { columnStarts, targets, weights } = this.connectome;
    const { weightScale } = this.connectome.config;
    const { spiked, spikeCount, synapticInput } = this;
    synapticInput.fill(0);
    for (let spike = 0; spike < spikeCount; spike++) {
      const source = spiked[spike];
      const end = columnStarts[source + 1];
      for (let entry = columnStarts[source]; entry < end; entry++) {
        synapticInput[targets[entry]] += weights[entry] * weightScale;
      }
    }
  }

  private integrate(): void {
    const { membraneTimeConstantMs, dtMs, spikeThreshold, resetPotential, refractoryPeriodMs } = this.connectome.config;
    const decay = dtMs / membraneTimeConstantMs;
    const { potential, refractory, synapticInput, externalInput, spiked, spikes } = this;
    const neuronCount = potential.length;
    // Only last step's spikes are set, so clearing through that list is enough.
    for (let spike = 0; spike < this.spikeCount; spike++) spikes[spiked[spike]] = 0;
    let count = 0;
    for (let neuron = 0; neuron < neuronCount; neuron++) {
      const remaining = refractory[neuron];
      if (remaining > 0) {
        potential[neuron] = resetPotential;
        refractory[neuron] = remaining > dtMs ? remaining - dtMs : 0;
        continue;
      }
      const previous = potential[neuron];
      // Compared at the precision it is stored with, or the threshold would act differently.
      const next = Math.fround(previous + decay * (synapticInput[neuron] + externalInput[neuron] - previous));
      if (next >= spikeThreshold) {
        potential[neuron] = resetPotential;
        refractory[neuron] = refractoryPeriodMs;
        spikes[neuron] = 1;
        spiked[count++] = neuron;
      } else {
        potential[neuron] = next;
      }
    }
    this.spikeCount = count;
  }
}
