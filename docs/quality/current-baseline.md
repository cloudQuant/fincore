# Current Quality Baseline

Generated: `2026-12-06T11:55:31.835055+00:00`

## Provenance

- Source commit: `b5c24f25afbaba66827bf59a815b72e8ee65d64f`
- Dirty state: `False`
- Tracked diff SHA256: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- Untracked manifest SHA256: `44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a`
- Disposable-copy manifest SHA256: `9d136998362cc28bf7994b73c67db2311bdcc52b076a56829ab895608be6b049`
- Manifest exclusions: `docs/quality/current-baseline.json, docs/quality/current-baseline.md`

## Environment

- python: `3.12.11 (main, Jun  3 2025, 15:41:47) [Clang 17.0.0 (clang-1700.0.13.3)]`
- numpy: `2.5.5`
- pandas: `3.1.2`
- scipy: `1.18.1`
- matplotlib: `3.11.2`

## Test Runs

| Run | Selector | Discovered | Selected | Passed | Skipped | Warnings | Duration | Exit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| trusted-baseline | `not slow and not integration` | 2211 | 2210 | 2190 | 20 | 3 | 137.046s | 0 |
| serial | `serial` | 2211 | 3 | 3 | 0 | 1 | 5.959s | 0 |
| non-serial-single | `not serial and not slow and not integration` | 2211 | 2207 | 2187 | 20 | 3 | 277.951s | 0 |
| non-serial-xdist | `not serial and not slow and not integration` | 2211 | 2207 | 2187 | 20 | 11 | 116.214s | 0 |
| branch-coverage | `not slow and not integration` | 2211 | 2210 | 2190 | 20 | 3 | 531.865s | 0 |

## Branch Coverage

- Total: `80.0%`

## Integrity

- trusted-baseline: `True`
- serial: `True`
- non-serial-single: `True`
- non-serial-xdist: `True`
- branch-coverage: `True`
