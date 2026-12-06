# Current Quality Baseline

Generated: `2026-12-06T09:47:10.755455+00:00`

## Provenance

- Source commit: `fcc6a4a1ef50eebe8c8d2a91700d78c9ef9b12b4`
- Dirty state: `False`
- Tracked diff SHA256: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- Untracked manifest SHA256: `44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a`
- Disposable-copy manifest SHA256: `2b6e05e66110cfc32658c4d46ee3b7cd06576ab5b4aeb82246be6ed164c25f79`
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
| trusted-baseline | `not slow and not integration` | 2211 | 2210 | 2190 | 20 | 3 | 515.098s | 0 |
| serial | `serial` | 2211 | 3 | 3 | 0 | 1 | 29.796s | 0 |
| non-serial-single | `not serial and not slow and not integration` | 2211 | 2207 | 2187 | 20 | 3 | 474.354s | 0 |
| non-serial-xdist | `not serial and not slow and not integration` | 2211 | 2207 | 2187 | 20 | 11 | 157.669s | 0 |
| branch-coverage | `not slow and not integration` | 2211 | 2210 | 2190 | 20 | 3 | 406.371s | 0 |

## Branch Coverage

- Total: `80.0%`

## Integrity

- trusted-baseline: `True`
- serial: `True`
- non-serial-single: `True`
- non-serial-xdist: `True`
- branch-coverage: `True`
