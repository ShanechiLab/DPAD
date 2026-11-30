# Attribution

This package provides a PyTorch implementation of dissociative and prioritized
analysis of dynamics (DPAD). The method and original TensorFlow implementation
are described in:

Omid G. Sani, Bijan Pesaran, and Maryam M. Shanechi. Dissociative and prioritized
modeling of behaviorally relevant neural dynamics using recurrent neural
networks. Nature Neuroscience (2024).
https://doi.org/10.1038/s41593-024-01731-2

Original implementation: https://github.com/ShanechiLab/DPAD

Bidirectional smoothing (`xSmth`), downstream autonomous forecasting, and this
PyTorch implementation are introduced in:

Omid G. Sani\*, Mohammad Hosseini\*, Trisha Jha\*, and Maryam M. Shanechi.
Preferential dynamic modeling with forward-backward smoothing. NeurIPS (2026).
https://openreview.net/pdf?id=vFZhylvjKq

Copyright (c) 2024 University of Southern California.
Omid G. Sani, Mohammad Hosseini, and Maryam M. Shanechi
Shanechi Lab, University of Southern California

The copyright and distribution terms of the original project are preserved in
LICENSE.md. This is a research/noncommercial license, not an MIT or BSD license.
No fitted models, benchmark-specific model selections, or private experiment
records are included in this distribution. The original public simulation
dataset is redistributed in a safe numeric format, with provenance in
data/README.md. Its example notebooks include actual public-data tutorial
metrics and plots, not private benchmark records.

The recurrent cells, state update equations, decoder construction, staged
training losses, Gaussian filter, and convex ensemble optimizer are retained
from the existing PyTorch implementation. The public API, examples, packaging,
checkpoint format, input validation, and documentation are provided separately.
