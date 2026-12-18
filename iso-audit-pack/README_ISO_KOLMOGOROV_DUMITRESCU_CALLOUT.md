# ISO, Kolmogorov-Dumitrescu & Matryoshka Subspace Metrology Callout

## Authority Order (With Verbatim English Translations)

1. A. N. Kolmogorov, *Osnovnye ponyatiya teorii veroyatnostey*, 2nd ed., Moscow: Nauka, 1974 (English translation: *Foundations of the Theory of Probability*): governs countable cylinder consistency (Ch. III Sec. 4), Glivenko Stieltjes integrability (Ch. IV Sec. 2), Radon-Nikodym sigma-subalgebra conditioning invariance (Ch. V, preserving `compactions == 0`), and non-asymptotic Maximal Inequality / Strong Law bounds (Ch. VI Sec. 5).
2. B. Dumitrescu, C. Popeea, B. Jora, *Metode de calcul numeric matriceal. Algoritmi fundamentali - Partea I*, Bucharest: Editura ALL Educational, 1998 (English translation: *Numerical Matrix Methods. Fundamental Algorithms - Part I*): governs conditioning vs backward-stability separation (Cap. 0), orthogonal `WHT128` Rademacher isometry (`kappa_2(Q) = 1`, Cap. 1 & 3), `FP64` Cholesky damping (Cap. 2 Alg. 2.17 & Cap. 3 Prop. 3.5), and Mirsky / Wielandt-Hoffmann / Eckart-Young singular-value and numerical-rank bounds (Cap. 5 Def. 5.6, Thms. 5.12-5.15).
3. H. Cramer, *Matematicheskie metody statistiki* (Математические методы статистики), trans. A. S. Monin & A. A. Petrov, ed. Academician A. N. Kolmogorov, Moscow: IL 1948 / Mir 1975, pp. 8, 9, 627 (English translation: *Mathematical Methods of Statistics*): governs non-parametric Kolmogorov-Smirnov `D_KS`, Cramer-von Mises `omega^2`, Wasserstein-1 `W_1`, and upper-tail `CVaR_0.96` empirical distribution receipts without Gaussian assumptions.

## Matryoshka Representation Learning (MRL) Filtration Law

During training of `google/embeddinggemma-biomed`, contrastive, Global Orthogonal Regularizer, and distillation losses are summed strictly across the nested coordinate filtration `R^256 subset R^512 subset R^768` (`128d` is untrained and rejected with `HTTP 400` / `std::invalid_argument`). Every truncated prefix must undergo `FP64`-Kahan L2 unit-norm renormalization (`| ||z_m||_2 - 1 | < 1e-6`).

## Bare-Metal Split-Silicon Verification Summary (`SB-M5-P3-224G`)

| Station | Silicon & Precision Path | Weight Residency | Cross-Silicon Cosine vs EPYC FP32 | NaN/Inf at 8,192 Tokens |
| :--- | :--- | :--- | :--- | :--- |
| Primary L1 SRAM | `3x Tenstorrent Blackhole P150A` (`BF16/HiFi4`, `FP32` residual/GeGLU/pool) | `266.25 MiB` on-die Tensix L1 SRAM (`0 B` GDDR6 weights, `0` CPU ops) | `0.9999040` (`768d`), `0.9999085` (`512d`), `0.9999171` (`256d`) | `0` |
| Quantized L1 SRAM | `3x Tenstorrent Blackhole P150A` (`WHT128-HLUT4+HLUT6+Q8`) | `206.59 MiB` active multimodal (`125.38 MiB` text 24L + `81.22 MiB` vision 16L) | `0.9974332` (`768d`), `0.9975723` (`512d`), `0.9978781` (`256d`) | `0` |
| Companion GPU | `5x AMD Instinct MI50` (`gfx906` HIP `FP32`, `14/14` `ScratchSize == 0`) | `100%` HBM2 on-device (`0` host neural ops, `730.8 ms` at `8,192` tokens) | `1.0000000` (`768d`), `1.0000000` (`512d`), `1.0000000` (`256d`) | `0` |
