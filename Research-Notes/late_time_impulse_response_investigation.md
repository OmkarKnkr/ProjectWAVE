# Project WAVE — Research Note

## Investigation of Late-Time Impulse Response Behaviour in Lossy Transmission Lines

**Status:** Investigation completed — physical interpretation unresolved  
**Project:** WAVE (Wave Analysis and Visualisation Environment)  
**Date:** 27 December 2026

---

### 1. Objective

During the development and testing of Project WAVE, an extended impulse response was observed when modelling signal propagation through lossy transmission lines using frequency-dependent RLGC parameters.

The impulse response exhibited a late-time tail extending well beyond the expected propagation delay.

The purpose of this investigation was to examine the numerical stability of this response and explore whether its late-time behaviour could be associated with low-frequency components of the transmission-line transfer function.

The investigation focused on:

- FFT window-length dependence.
- Impulse response convergence.
- Frequency-dependent propagation characteristics.
- Low-frequency spectral contributions.
- DC component removal.
- Time-region sensitivity to frequency filtering.

The physical origin of the observed late-time tail remains unresolved.

---

### 2. Transmission-Line Model

The investigation used the frequency-domain propagation model:

\[
\gamma(\omega)=
\sqrt{(R+j\omega L)(G+j\omega C)}
\]

The propagation transfer function was:

\[
H(\omega)=e^{-\gamma(\omega)l}
\]

Where:

- \(R\) is series resistance per unit length.
- \(L\) is series inductance per unit length.
- \(G\) is shunt conductance per unit length.
- \(C\) is shunt capacitance per unit length.
- \(l\) is transmission-line length.

The impulse response was obtained using an inverse real Fourier transform of the transfer function.

The principal investigation parameters were:

| Parameter | Value |
|---|---:|
| Inductance | 250 nH/m |
| Capacitance | 100 pF/m |
| Conductance | 1 µS/m |
| Resistance | 50, 100 and 200 Ω/m |
| Transmission-line length | 5 m |
| Time step | 0.025 ns |

The nominal high-frequency propagation velocity was:

\[
v_p=\frac{1}{\sqrt{LC}}
=2\times10^8\text{ m/s}
\]

The corresponding propagation delay for a 5 m line was:

\[
t_d=\frac{5}{2\times10^8}
=25\text{ ns}
\]

This is the nominal high-frequency propagation delay, not necessarily the time of the dominant impulse-response peak under all model conditions.

---

### 3. FFT Window-Length Investigation

The first investigation examined whether the calculated impulse response depended on FFT length.

Different FFT lengths were used while maintaining the same time step and physical transmission-line parameters.

The comparison was performed over the interval from 25 ns to 3000 ns.

The extended comparison used FFT lengths of:

- 524288 samples
- 1048576 samples
- 2097152 samples

The largest FFT result was used as a numerical comparison reference, not as an exact physical solution.

#### Observations

| Resistance | Mean relative error at 524288 | Mean relative error at 1048576 |
|---|---:|---:|
| 50 Ω/m | 5.3633% | 1.2758% |
| 100 Ω/m | 5.4477% | 1.2964% |
| 200 Ω/m | 5.6411% | 1.3432% |

The comparison indicates that doubling the FFT length substantially reduced the discrepancy relative to the largest tested FFT.

The dominant impulse-response peak was comparatively stable, while the late-time response showed greater sensitivity to FFT length.

#### Interpretation

The results indicate numerical window-length dependence in the calculated impulse response.

They provide encouraging evidence of improved numerical convergence over the investigated interval, but do not establish convergence to the exact physical impulse response.

The largest FFT result cannot be treated as ground truth.

---

### 4. Frequency-Dependent Propagation Investigation

The propagation constant was examined over a frequency range from 1 Hz to 10 GHz.

The low-frequency approximation was compared against the exact RLGC propagation constant.

At sufficiently low frequencies, the approximate expressions were:

\[
\alpha(\omega)\approx\sqrt{RG}
\]

\[
\beta(\omega)\approx
\omega\frac{RC+LG}{2\sqrt{RG}}
\]

The exact and approximate results were closely matched at the lowest investigated frequencies.

At higher frequencies, the low-frequency approximation progressively diverged from the exact model, as expected.

The DC attenuation values were:

| Resistance | DC attenuation |
|---|---:|
| 50 Ω/m | 0.0070711 Np/m |
| 100 Ω/m | 0.0100000 Np/m |
| 200 Ω/m | 0.0141421 Np/m |

At high frequencies, the phase constant approached:

\[
\beta(\omega)\rightarrow\omega\sqrt{LC}
\]

#### Interpretation

The investigation confirmed the expected low- and high-frequency limiting behaviour of the propagation constant.

However, this does not establish that low-frequency components dominate the late-time impulse response.

---

### 5. Low-Frequency Spectral Contribution Investigation

A frequency-domain filtering experiment was conducted to investigate the sensitivity of the impulse response to low-frequency spectral components.

The initial FFT configuration was:

| Parameter | Value |
|---|---:|
| FFT length | 524288 |
| Time step | 0.025 ns |
| Frequency resolution | 76.294 kHz |

The frequency resolution was calculated as:

\[
\Delta f=\frac{1}{N\Delta t}
\]

Smooth raised-cosine high-pass filters were applied with different cutoff frequencies.

The first experiment used 1 kHz, 10 kHz and 100 kHz cutoffs.

The 1 kHz and 10 kHz filters affected only the DC bin because both cutoff frequencies were below the first nonzero FFT frequency bin.

Consequently, those two filtered responses were identical.

The experiment established that the original DC contribution was approximately:

\[
H(0)/(N\Delta t)
=73643.67
\]

This explained the constant difference observed when the DC component was removed.

#### Corrected experiment

The investigation was repeated with higher cutoff frequencies:

- 100 kHz
- 250 kHz
- 500 kHz
- 1 MHz

The DC contribution was explicitly removed before comparing the original and filtered responses.

The mean absolute difference and RMS difference increased as the cutoff frequency increased.

| Cutoff | Mean absolute difference | RMS difference |
|---|---:|---:|
| 100 kHz | 99,825.70 | 103,540.30 |
| 250 kHz | 169,701.85 | 203,071.25 |
| 500 kHz | 200,655.35 | 306,072.43 |
| 1 MHz | 214,592.999 | 421,428.35 |

These results demonstrate that suppressing progressively more low-frequency spectral content changes the overall impulse response.

They do not, by themselves, establish the physical contribution of those frequencies to the late-time tail.

---

### 6. Time-Region Sensitivity Investigation

To determine whether low-frequency filtering affected the late-time response more strongly than the dominant impulse, the comparison was divided into three time regions:

1. Main impulse: 25–100 ns.
2. Early tail: 100–500 ns.
3. Late tail: 500–3000 ns.

The RMS difference between the original non-DC response and each filtered response was calculated independently for each region.

#### Results

| Cutoff | Main impulse | Early tail | Late tail |
|---|---:|---:|---:|
| 100 kHz | 126,631.64 | 127,673.10 | 98,328.36 |
| 250 kHz | 328,298.26 | 330,549.02 | 168,398.27 |
| 500 kHz | 661,474.98 | 642,489.95 | 179,741.78 |
| 1 MHz | 1,226,070.64 | 996,397.53 | 86,030.04 |

#### Observations

- The main impulse and early tail were strongly affected by low-frequency suppression.
- The late-tail RMS difference did not increase consistently with cutoff frequency.
- At 1 MHz, the late-tail RMS difference decreased considerably despite a substantial increase in the main impulse difference.

#### Interpretation

The results do not support a simple relationship in which progressively removing low-frequency components progressively removes or changes the late-time tail.

The filtering operation modifies the overall waveform and can introduce ringing. Therefore, the RMS difference cannot be interpreted directly as the physical energy contribution of the suppressed frequency band.

The experiment establishes spectral sensitivity but does not identify the physical origin of the late-time behaviour.

---

### 7. Conclusions

The investigation produced the following findings:

1. The calculated impulse response exhibits sensitivity to FFT window length, particularly in its late-time region.
2. Increasing FFT length improves agreement between numerical results over the investigated interval.
3. The dominant impulse-response peak is more stable than the late-time response.
4. The frequency-dependent RLGC propagation constant exhibits the expected low- and high-frequency limiting behaviour.
5. The DC component contributes a constant term to the finite-length inverse Fourier representation.
6. Low-frequency filtering significantly modifies the impulse response.
7. The effect of low-frequency filtering is not consistently stronger in the late-time region than in the main impulse region.

**The physical interpretation of the late-time impulse response remains unresolved.**

The available experiments are insufficient to establish whether the observed tail is primarily associated with the physical dispersion and attenuation of the RLGC model, finite-bandwidth effects, FFT windowing, or a combination of these factors.

No definitive physical explanation is claimed at this stage.

---

### 8. Limitations

The following limitations must be considered when interpreting the results:

- The largest FFT length tested is a numerical comparison reference, not an exact solution.
- The inverse Fourier transform operates over a finite frequency grid.
- Frequency resolution is limited by FFT length and sampling interval.
- High-pass filtering changes the waveform and may introduce ringing.
- The investigated RLGC parameters are frequency-independent values in the model, rather than experimentally measured frequency-dependent material and conductor characteristics.
- The investigation does not independently establish the causality or physical validity of the late-time response.
- RMS differences quantify waveform changes, not direct physical energy contributions from individual frequency bands.

---

### 9. Future Work

Further work should focus on independent validation rather than additional exploratory cutoff sweeps.

The following investigations are proposed:

1. Validate lossless propagation against analytical transmission-line solutions.
2. Validate lossy propagation against independently calculated RLGC transfer functions.
3. Verify reflection coefficients and multiple-reflection arrival times analytically.
4. Investigate causality and numerical stability using independently constructed reference cases.
5. Revisit the late-time impulse response if independent validation identifies discrepancies requiring further investigation.

Until then, the late-time impulse response should be treated as an observed numerical-model behaviour whose physical interpretation has not yet been established.

---

**Research status:** Documented and provisionally closed pending independent analytical validation.

**Project:** WAVE — Wave Analysis and Visualisation Environment  
**Author:** Omkar Vinod Kunkolienker
