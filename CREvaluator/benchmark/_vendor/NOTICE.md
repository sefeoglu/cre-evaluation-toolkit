# Vendored third-party code

Source files (code, configs, scripts) of the following CRE methods are included
unmodified from their upstream repositories, at the pinned commits listed in
`CREvaluator/benchmark/tools.py`. Datasets, figures, checkpoints and embeddings
are excluded.

| Directory | Upstream | Commit |
|---|---|---|
| rp_cre | https://github.com/fd2014cl/RP-CRE | 210b3975 |
| crl | https://github.com/thuiar/CRL | bcc06732 |
| aca | https://github.com/Wangpeiyi9979/ACA | 89823841 |
| kip_framework | https://github.com/HITSZ-HLT/KIL-Frame (`kip-frame/`) | 78e2b4df |
| dp_cre | https://github.com/kg4sci/DP-CRE | a22c48db |

These code bases are covered by their authors' copyrights, **not** by
CREvaluator's MIT license. At the time of vendoring their repositories
contained no license file; confirm redistribution terms with the authors before
publishing a release. CEAR (GPL-3.0) is deliberately not vendored.
