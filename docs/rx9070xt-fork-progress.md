# VIctory-Fast on Radeon RX 9070 XT

This fork records source changes to the Windows compatibility layer, their regression tests and the experimental branches used to evaluate them. The compatibility-layer changes are licensed under GPL-3.0-or-later. The repository's [asset policy](asset-policy.md) describes the upstream BCPack exception.

## Verified build from 28 November 2026

The tested source is [`c3efe3f`](https://github.com/r0mch1ck/VIctory-Fast/tree/c3efe3f5d119e891daf3950c8e9c09c2393bd934) on `perf/fork-council-85474f2`. The control is [`85474f2`](https://github.com/r0mch1ck/VIctory-Fast/tree/85474f2d74c798ced4c7457cb06af9257b6a79e8). The build completed 1,443 workspace tests. The D3D12 replay produced matching frames on both revisions and a median warmed GPU time of 0.13 ms on RX 9070 XT. The recorded timings are from generated test workloads. Game frame rates and input latency were unmeasured.

| Change | Verification |
| --- | --- |
| Descriptor heap scan with a per-phase bitmask and a linear merge of sorted slot lists | A generated heap of 83,000 slots ran 0.039–0.070 ms faster per selection and merge phase. Each measured update pattern improved in all 31 pairs and produced the same ordered slot list. |
| Overwrite a previous D3D12 constant buffer view when its description is null | The same generated guest observed a stale descriptor on the control and an empty descriptor on the updated Release. |
| Include temporary DirectStorage payloads in the admission budget | A simulated queue at a 64 MiB budget now admits two requests with 32 MiB intermediates at a time. The control admitted all eight. |

The descriptor changes adapt [UwUCammie's mask](https://github.com/Marvisak/VIctory/commit/888bf1e2fea81108953826cd47b8be00bd804d41) and [CamjamPNG's merge](https://github.com/CamjamPNG/VIctory-Fast/commit/a6290ced1fbd61e811364f3e0033ac9d5eec34eb). The runtime fixes adapt [Marvisak #2449](https://github.com/Marvisak/VIctory/pull/2449) and [Marvisak #3657](https://github.com/Marvisak/VIctory/pull/3657).

## Experiments

[`perf/fork-dirty-85474f2`](https://github.com/r0mch1ck/VIctory-Fast/tree/perf/fork-dirty-85474f2) contains a port of [VIctorious's change tracking](https://github.com/randomguy12000/VIctorious/commit/acff6c396bc75c256558f4a7a0dab93de7c00f23). The measured gain was 24.55 μs per submission at 8 of 3,400 changed buffers, with a 76.55 μs cost at 3,400 of 3,400 changed buffers. The verified branch uses the original submission loop.

The `perf/`, `fix/`, `verify/` and `publish/` branches preserve the earlier source revisions and the results of experiments for comparison. Use the revision identified as verified above for this set of measurements.
