# Health AI Developer Foundations (HAI-DEF) Terms of Use — Section 3.1 & 3.2 Pass-Through Notice

## Mandatory Redistribution Notice (HAI-DEF Section 3.1)

> **HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at https://developers.google.com/health-ai-developer-foundations/terms**

## Prominent Modification Statement (HAI-DEF Section 3.1(c))

The quantized checkpoint artifact (`embeddinggemma-biomed-wht128-hlut4-q8.safetensors`) published on Hugging Face at `kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4` (`v1.0.1-edition-a1-kolmogorov-dumitrescu`) is a deterministic post-training mathematical derivative of `google/embeddinggemma-biomed` produced by `bespoke ontology` (`the kitchen`):
1. Unused `300M`-parameter audio tower tensors are removed, retaining `100%` of the active `440M`-parameter multimodal backbone (`271M` text/single-cell 24L + `167.8M` vision 16L).
2. Orthonormal signed Walsh-Hadamard `WHT128` Rademacher rotations (`kappa_2 = 1`) and `HLUT4` (vision 16L) + `Q8` (all 24L text attention, PLE, and Edition A.1 FIX-1 promoted `ffn_gate`/`ffn_up`/`ffn_down`) quantization are applied (`230,784,064 B` = `220.09 MiB` packed compute graph: `138.88 MiB` text + `81.22 MiB` vision; `565,121,600 B` = `538.94 MiB` single unsplit `8,192 B` DMA-aligned Safetensors shard) targeting Tenstorrent Blackhole P150A on-die Tensix L1 SRAM (`266.250 MiB` total L1, `0 B` GDDR6 compute weights) and AMD Instinct MI50 `gfx906` FP32 verification (`ISO 5725-2` `min_cos = 0.9996128` post-promotion vs `P150A BF16 L1`, `0.9974332` pre-promotion baseline; `0` NaN/Inf at `8,192` tokens).
3. Zero additional gradient training or patient data fine-tuning was performed on the upstream Google weights.

## Mandatory Pass-Through Use Restrictions (HAI-DEF Section 3.2)

By downloading, accessing, or using the derivative model weights from `kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4`, every downstream recipient agrees to comply with all Health AI Developer Foundations Terms of Use (`https://developers.google.com/health-ai-developer-foundations/terms`) and the Health AI Developer Foundations Prohibited Use Policy, including but not limited to:
1. **No Standalone Clinical Diagnosis or Treatment:** Neither the base model nor this quantized derivative is a cleared or approved medical device; outputs are for biomedical research and engineering evaluation only and must NOT be used without independent clinical validation and licensed clinician oversight.
2. **Pass-Through Redistribution Requirement:** Any further redistribution of these weights or derivatives thereof must retain this notice, the link to `https://developers.google.com/health-ai-developer-foundations/terms`, prominent modification statements, and these use restrictions.
3. **Companion Engine Licensing:** The pure-C++17, `gfx906` HIP, and Tenstorrent `TT-Metalium` source code in `bespokeontology/embeddinggemma-biomed-mi50-p150a` contains zero redistributed Google weights and is licensed independently under the Apache License, Version 2.0.
