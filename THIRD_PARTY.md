# Attribution

[The model](cachemuon/model.py) uses PyTorch's built-in transformer layer and keeps some names and structure from Andrej Karpathy's nanoGPT. The [nanoGPT MIT license](NANOGPT_LICENSE) applies to that code.

We use the separately installed `gram-newton-schulz` package (MIT) for Newton-Schulz. The [README](README.md#plotting-and-sources) cites the original optimizer algorithms. The bundled VerifierFarm source includes its [upstream license](handoff/verifierfarm/scaling_src/LICENSE). This repository provides no separate open-source license for the original study code.

The VerifierFarm prompt panels are included. The setup scripts download the OpenWebText tokens and pretrained GPT-2 weights from their original sources. Upstream terms apply to dataset access and use.
