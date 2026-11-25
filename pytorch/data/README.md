# Original public DPAD simulation

`public_sample.npz` contains the **complete, unchanged numeric arrays** from
[`data/sample_data.p` in public TensorFlow DPAD](https://github.com/ShanechiLab/DPAD/blob/41f108bc90252ced19fe3c8eda7eaff2e87c57b3/data/sample_data.p).
It is the dataset used by the original
[`DPAD_tutorial.ipynb`](https://github.com/ShanechiLab/DPAD/blob/41f108bc90252ced19fe3c8eda7eaff2e87c57b3/source/DPAD/example/DPAD_tutorial.ipynb),
not a newly generated substitute. The original project's license/attribution
are retained in LICENSE.md and NOTICE.md.

- 200,000 time samples; one neural signal `y`, one continuous behavior `z`,
  four ground-truth states `x`, and sample times `t`, all in original float64.
- One behaviorally relevant state (`n1=1`, `nx=4`). Neural dynamics and the
  neural readout are linear; behavior has a nonlinear sine-plus-linear readout.
- The original pickle SHA256 is
  `3b1c2448dad81988a7afbed47986889f218a5b482b92544e93ae8f27c66cc34e`.
- The NPZ embeds the public revision, source URL, source hash and hashes of
  all four unchanged arrays. It also contains the generating system's numeric
  matrices and behavior-readout coefficients for the tutorial reference only.

The safe NPZ representation loads with `allow_pickle=False`; ordinary use
requires NumPy, not TensorFlow, PSID, SymPy or the original Python classes.
No private dataset, trained weights or private experiment records are included.

## Conversion provenance

This optional one-time conversion requires the official TensorFlow package,
PSID and SymPy. It checks the trusted source hash **before** unpickling:

```bash
python -m pip install -r ../requirements-tensorflow.txt -e .. sympy
python tools/prepare_public_sample.py \
  --source /path/to/public/DPAD/data/sample_data.p \
  --output data/public_sample.npz
```

The conversion asserts bitwise equality of `x`, `y`, `z`, `t` against the
original. Do not use the conversion tool to load arbitrary/untrusted pickles.

## Tutorial protocol

As in the TF notebook, the first 90% is the outer training partition and the
last 10% is test. The final 20% of the outer training partition is validation:
144,000 fit samples / 36,000 validation samples / 20,000 test samples.
No shuffling occurs before these chronological splits.

The current PyTorch trainer expects independent equal-length training blocks.
Its tutorial uses contiguous 128-sample blocks within each partition, resetting
state between blocks; incomplete tail blocks are omitted for fitting/validation
loss (32 validation samples at the full size). Test scoring uses **all** 20,000
test samples as one continuous sequence, with no burn-in exclusion. The
TensorFlow reference uses the original continuous/stateful training path.
This is an explicitly documented optimization difference, not an assertion of
bitwise cross-framework equivalence.

The causal true-model reference gives behavior CC `0.5646288836802477` and
neural CC `0.1766355419898514` on this test sequence, reproducing the original
tutorial's rounded values `0.565` and `0.177`. Bidirectional smoothing has
access to future observations, so its scores are a different inference task.
