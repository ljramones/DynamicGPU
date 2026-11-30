The first candidate-only mock test used the wrong expected split at 4,096 keys. The expectation was corrected to 32 partitions of 128 before GPU timing began. The old mock log and final passing checks are preserved.

All GPU stages used one OS lock file. The first 4K comparison released its original stage lease directly to the continuously locked overnight controller, which held the same lock until final qualification finished. The job timeline verifies zero overlapping hardware jobs.

The operational attempt 021-audit4-edge exited 1. The Java diagnostic read the combine count as the visible length after the new two-head counter shifted the receipt layout. The Metal receipt itself was valid. The Java index was corrected and the entire untimed audit restarted. Model timings use the ordinary Metal bridge and are unaffected. The accepted retry is recorded separately.

The operational attempt 022-audit4-normal exited 1. The Java diagnostic read the combine count as the visible length after the new two-head counter shifted the receipt layout. The Metal receipt itself was valid. The Java index was corrected and the entire untimed audit restarted. Model timings use the ordinary Metal bridge and are unaffected. The accepted retry is recorded separately.

The operational attempt 035-audit32-original exited 1. The Java diagnostic read the combine count as the visible length after the new two-head counter shifted the receipt layout. The Metal receipt itself was valid. The Java index was corrected and the entire untimed audit restarted. Model timings use the ordinary Metal bridge and are unaffected. The accepted retry is recorded separately.
