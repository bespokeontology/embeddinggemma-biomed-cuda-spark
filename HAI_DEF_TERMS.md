# Health AI Developer Foundations (HAI-DEF) Terms of Use - Section 3.1 and 3.2 Pass-Through Notice

## Mandatory Redistribution Notice (HAI-DEF Section 3.1)

> **HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at https://developers.google.com/health-ai-developer-foundations/terms**

## Prominent Modification Statement (HAI-DEF Section 3.1(c))

The quantized checkpoint artifact (`embeddinggemma-biomed-wht128-hlut4-q8.safetensors`, `550,965,824 B`, `1,067` tensors) published on Hugging Face at `kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4` is a deterministic post-training mathematical derivative of `google/embeddinggemma-biomed` produced by `bespoke ontology` (`the kitchen`) on `2026-12-17`:

1. Unused `300M`-parameter audio tower tensors are removed, retaining `100%` of the active `440M`-parameter multimodal backbone (`271M` text/single-cell `24` layers + `167.8M` vision `16` layers).
2. Orthonormal signed Walsh-Hadamard `WHT128` Rademacher rotations (`kappa_2 = 1`) and `HLUT4` / `HLUT6` / `Q8` quantization are applied. The declared packed compute graph is `216,628,288 B` (`131,465,216 B` text `24L` + `85,163,072 B` vision `16L`) in a single `8,192 B` DMA-aligned header-end safetensors shard. The output dimension is `768` with trained Matryoshka shells `{768, 512, 256}`; `128d` truncation is untrained and rejected fail-closed. The canonical single-cell vocabulary contains `18,080` HGNC symbols.
3. Zero additional gradient training or patient-data fine-tuning was performed on the upstream Google weights.

## Mandatory Pass-Through Use Restrictions (HAI-DEF Section 3.2)

By downloading, accessing, or using the derivative model weights from `kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4`, every downstream recipient agrees to comply with all Health AI Developer Foundations Terms of Use (`https://developers.google.com/health-ai-developer-foundations/terms`) and the Health AI Developer Foundations Prohibited Use Policy, including but not limited to:

1. **No Standalone Clinical Diagnosis or Treatment:** Neither the base model nor this quantized derivative is a cleared or approved medical device; outputs are for biomedical research and engineering evaluation only and must NOT be used without independent clinical validation and licensed clinician oversight.
2. **Pass-Through Redistribution Requirement:** Any further redistribution of these weights or derivatives thereof must retain this notice, the link to `https://developers.google.com/health-ai-developer-foundations/terms`, prominent modification statements, and these use restrictions.
3. **Companion Engine Licensing:** The pure-C++17 host and CUDA 13.0 source code in `bespokeontology/embeddinggemma-biomed-cuda-spark` contains zero redistributed Google weights and is licensed independently under the Apache License, Version 2.0. No upstream or derivative weight files are staged in this repository.
