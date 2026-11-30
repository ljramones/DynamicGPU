from pathlib import Path
import json
r=Path(__file__).resolve().parent
j=lambda p:json.loads((r/p).read_text())
s=j('native-summary.json');f=j('frozen.json');o=j('overlap.json');rec=j('native-run.json')
selected=sorted(s['margin_le_0p10'],key=lambda x:x['position'])
table=['| Absolute position | Continuation offset | Native first ID | Native second ID | Logit margin |',
       '| ---: | ---: | ---: | ---: | ---: |']
for v in selected:
    table.append(f"| {v['position']} | {v['position']-32768} | {v['top1']} | {v['top2']} | {v['margin']:.6f} |")
blocks=['# Independent 32K prompt and native oracle',
    'The fixture uses a continuous passage from Arthur Conan Doyle’s 1892 collection *The Adventures of Sherlock Holmes*. Its first 32,768 IDs form the prefix. The following 128 IDs form the teacher-forced continuation. The complete benchmark input was frozen before observing either the native logits or any candidate output. [Electronic source](https://www.gutenberg.org/ebooks/1661)',
    f"The 128-token continuation occurs {o['full_suffix_occurrences']} times in the prefix. The longest contiguous match between any part of the continuation and any part of the prefix is {o['max_common_contiguous']} tokens. The first {o['longest_continuation_leading_span_in_prefix']} continuation tokens appear together elsewhere in the prefix. The longest match from the end of the prefix to the beginning of the continuation is {o['longest_prefix_ending_span_equal_continuation_leading']} tokens.",
    f"The pinned llama.cpp reference produced {s['vector_count']} finite FP32 vectors with {s['vocabulary_size']:,} entries each. On the {s['known_next_tokens']} positions with a known next token, the reference predicted {s['correct_next_tokens']}. Position 32,767 predicts the first continuation ID, and position 32,894 predicts the last. Position 32,895 supplies the final correctness vector and has no known next ID.",
    f"The minimum native top-two margin across all 129 vectors was {s['minimum_margin']:.6f} logits, and the median was {s['median_margin']:.6f}. The predeclared threshold of 0.10 identified {len(selected)} closely ranked positions. The earlier repeated-text fixture had a minimum margin above 5 logits across the 128 preceding prediction vectors.",
    '\n'.join(table),
    'The native run used the same checkpoint, library binaries, context depth, prompt chunk size, complete host readback, and exclusive GPU lock as the Step 18 comparison. Collection included writing output vectors to local disk. The capture interval therefore serves only as a diagnostic. The vectors were hashed after capture; the legacy capture_hashing_in_timing field in native-run.json covers capture-file overhead and does not isolate hashing.',
    f"Frozen token SHA-256 is `{f['token_sha256']}`. Individual native vector digests and the top-two ledger are in native-vectors.csv. The full vectors remain under {r}/native. The compact review includes the excerpt, source, tokenizer flags, protocol, source checksums and native hash ledger.",
    'The oracle supplies numerical evidence for one additional sequence. The candidate’s per-position numerical gates and whole-response performance require separate runs.']
(r/'findings.md').write_text('\n\n'.join(blocks)+'\n')
