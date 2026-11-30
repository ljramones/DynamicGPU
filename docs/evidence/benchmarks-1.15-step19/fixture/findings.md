# Independent 32K prompt and native oracle

The fixture uses a continuous passage from Arthur Conan Doyle’s 1892 collection *The Adventures of Sherlock Holmes*. Its first 32,768 IDs form the prefix. The following 128 IDs form the teacher-forced continuation. The complete benchmark input was frozen before observing either the native logits or any candidate output. [Electronic source](https://www.gutenberg.org/ebooks/1661)

The 128-token continuation occurs 0 times in the prefix. The longest contiguous match between any part of the continuation and any part of the prefix is 5 tokens. The first 3 continuation tokens appear together elsewhere in the prefix. The longest match from the end of the prefix to the beginning of the continuation is 0 tokens.

The pinned llama.cpp reference produced 129 finite FP32 vectors with 128,256 entries each. On the 128 positions with a known next token, the reference predicted 65. Position 32,767 predicts the first continuation ID, and position 32,894 predicts the last. Position 32,895 supplies the final correctness vector and has no known next ID.

The minimum native top-two margin across all 129 vectors was 0.001980 logits, and the median was 1.216875. The predeclared threshold of 0.10 identified 3 closely ranked positions. The earlier repeated-text fixture had a minimum margin above 5 logits across the 128 preceding prediction vectors.

| Absolute position | Continuation offset | Native first ID | Native second ID | Logit margin |
| ---: | ---: | ---: | ---: | ---: |
| 32805 | 37 | 13 | 11 | 0.040991 |
| 32876 | 108 | 45825 | 9808 | 0.087923 |
| 32878 | 110 | 596 | 323 | 0.001980 |

The native run used the same checkpoint, library binaries, context depth, prompt chunk size, complete host readback, and exclusive GPU lock as the Step 18 comparison. Collection included writing output vectors to local disk. The capture interval therefore serves only as a diagnostic. The vectors were hashed after capture; the legacy capture_hashing_in_timing field in native-run.json covers capture-file overhead and does not isolate hashing.

Frozen token SHA-256 is `f6459fe7fd15fc4442810278d29ba37a6f0ddde76aee15e1290c6489bd17e6e0`. Individual native vector digests and the top-two ledger are in native-vectors.csv. The full vectors remain under /private/tmp/step19-fixture/native. The compact review includes the excerpt, source, tokenizer flags, protocol, source checksums and native hash ledger.

The oracle supplies numerical evidence for one additional sequence. The candidate’s per-position numerical gates and whole-response performance require separate runs.
