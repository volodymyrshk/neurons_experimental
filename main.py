import numpy as np

rest = -70.0
reset = -75.0
threshold = -55.0
tau_ms = 10.0
dt_ms = 0.1
refractory_ms = 2.0
# Nearest-spike STDP. A positive gap means the presynaptic cell fired first.
tau_plus = 20.0
tau_minus = 20.0
A_plus = 0.1
A_minus = 0.12
weight_max = 20.0

n = 100
n_exc = 80
# Neurons 0..79 excite. Neurons 80..99 inhibit.

rng = np.random.default_rng(42)
voltage = np.full(n, rest)
# 12 mV of current holds a cell at -58, just under the threshold.
# The first five excitatory cells are driven hard enough to spike on their own.
current = np.full(n, 12.0)
current[:5] = 20.0
refractory_left = np.zeros(n)
incoming = np.zeros(n)

connections = rng.random((n, n)) < 0.1
np.fill_diagonal(connections, False)

# Column j is every outgoing synapse of neuron j.
# Dale's principle: a cell is either excitatory or inhibitory, never both.
weights = np.zeros((n, n))
weights[:, :n_exc] = rng.uniform(4.0, 8.0, size=(n, n_exc))
weights[:, n_exc:] = -rng.uniform(12.0, 20.0, size=(n, n - n_exc))
weights *= connections
np.fill_diagonal(weights, 0.0)
weights_before = weights.copy()
last_spike = np.full(n, -np.inf)

spike_counts = np.zeros(n, dtype=int)
print("time (ms)    excitatory spikes    inhibitory spikes")

bin_exc = 0
bin_inh = 0
for step in range(1000):
    time_ms = step * dt_ms

    active = refractory_left <= 0
    refractory_left[~active] -= dt_ms

    voltage[active] += incoming[active]

    leak = -(voltage - rest)
    step_v = (dt_ms / tau_ms) * (leak + current)
    voltage[active] += step_v[active]

    spiking = voltage > threshold
    voltage[spiking] = reset
    refractory_left[spiking] = refractory_ms

    spikes = spiking.astype(float)
    incoming = weights @ spikes

    # Learn after the spike has already been delivered with the old weight.
    if spiking.any():
        fired_earlier = np.isfinite(last_spike) & (last_spike < time_ms)
        gap = time_ms - last_spike

        # Spiking cell is postsynaptic. Earlier presynaptic spikes strengthen
        # the excitatory synapse onto it. weights[post, pre].
        ltp = np.zeros(n)
        ltp[fired_earlier] = A_plus * np.exp(-gap[fired_earlier] / tau_plus)
        ltp[n_exc:] = 0.0
        weights[spiking] += ltp * connections[spiking]

        # Spiking excitatory cell is presynaptic. Posts that fired earlier
        # weaken that outgoing synapse. weights[post, pre].
        exc_spiking = spiking.copy()
        exc_spiking[n_exc:] = False
        if exc_spiking.any():
            ltd = np.zeros(n)
            ltd[fired_earlier] = -A_minus * np.exp(-gap[fired_earlier] / tau_minus)
            weights[:, exc_spiking] += ltd[:, None] * connections[:, exc_spiking]

        np.clip(weights[:, :n_exc], 0.0, weight_max, out=weights[:, :n_exc])
        last_spike[spiking] = time_ms

    spike_counts += spiking
    bin_exc += int(spiking[:n_exc].sum())
    bin_inh += int(spiking[n_exc:].sum())
    if (step + 1) % 100 == 0:
        print(f"{time_ms + dt_ms:7.1f}    {bin_exc:18d}    {bin_inh:18d}")
        bin_exc = 0
        bin_inh = 0

print()
print(f"excitatory spikes:  {int(spike_counts[:n_exc].sum())}")
print(f"inhibitory spikes:  {int(spike_counts[n_exc:].sum())}")
print(f"cells that fired:   {int((spike_counts > 0).sum())} / {n}")

exc_synapses = connections[:, :n_exc]
delta = (weights - weights_before)[:, :n_exc]
print(f"excitatory synapses: {int(exc_synapses.sum())}")
print(f"strengthened:       {int(((delta > 0) & exc_synapses).sum())}")
print(f"weakened:           {int(((delta < 0) & exc_synapses).sum())}")
print(f"largest increase:   {delta[exc_synapses].max():.4f} mV")
print(f"largest decrease:   {delta[exc_synapses].min():.4f} mV")
