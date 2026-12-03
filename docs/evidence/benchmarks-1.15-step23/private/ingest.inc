    private long graphSyncs;
    private long graphGpuNs;
    long graphSubmissions() { return graphSyncs; }
    long graphGpuNs() { return graphGpuNs; }

    /** Test-only packed prefill. Arrays exclude their final token, which both arms process through decodeFour. */
    void ingestPacked(List<PagedKvCache.Sequence> requests, int[][] ids) {
        int n = requests.size();
        if (n != ids.length || n != 4) throw new IllegalArgumentException("Expected four requests");
        int[] counts = new int[n], offsets = new int[n], starts = new int[n];
        int total = 0;
        for (int r = 0; r < n; r++) {
            offsets[r] = total;
            counts[r] = ids[r].length - 1;
            starts[r] = requests.get(r).tokens();
            if (counts[r] < 1) throw new IllegalArgumentException("Empty private segment");
            total = Math.addExact(total, counts[r]);
        }
        if (total > BATCH) throw new IllegalArgumentException("Too many packed rows");
        var input = ByteBuffer.allocate(2 * D * total).order(ByteOrder.LITTLE_ENDIAN);
        var pos = ByteBuffer.allocate(4 * total).order(ByteOrder.LITTLE_ENDIAN);
        for (int r = 0; r < n; r++) for (int j = 0; j < counts[r]; j++) {
            for (float value : file.embedding(ids[r][j])) input.putShort(Float.floatToFloat16(value));
            pos.putInt(starts[r] + j);
        }
        try (var encoder = device.encoder()) {
            try (var dst = x0.slice(0, input.capacity()); var p = positions.slice(0, pos.capacity())) {
                encoder.upload(dst, input.array()).upload(p, pos.array());
            }
            for (int r = 0; r < n; r++) cache.reserve(encoder, requests.get(r), counts[r]);
            for (int i = 0; i < layers.length; i++) {
                var in = i % 2 == 0 ? x0 : x1;
                var out = i % 2 == 0 ? x1 : x0;
                packedLayer(encoder, requests, i, counts, offsets, starts, total, in, out);
            }
            try (var submission = device.queue().submit(encoder)) { await(submission); }
        }
    }

    private void attendPrivate(GpuCommandEncoder e, PagedKvCache.Sequence seq, int layer,
            int count, int offset, int start) {
        try (var keyRows = kr.slice(2L * KD * offset, 2L * KD * count);
             var valueRows = v.slice(2L * KD * offset, 2L * KD * count);
             var queryRows = qr.slice(2L * D * offset, 2L * D * count);
             var outRows = tokenOutput.slice(2L * D * offset, 2L * D * count)) {
            cache.write(e, layer, seq, start, keyRows, valueRows, count, HD, KD);
            var shape = new AttentionF16.Shape(H, count, start + count, HD, (float)(1/Math.sqrt(HD)),
                                               true, KV, start + count);
            if (count == 1) {
                attention.encode(e, queryRows, cache, layer, seq, outRows, shape);
            } else {
                var hsrc = StridedView.of(0, new long[]{H,count,HD}, new long[]{HD,D,1});
                var hdst = StridedView.of(0, new long[]{H,count,HD}, new long[]{(long)count*HD,HD,1});
                cast.cast(e, Cast.Type.FP16, Cast.Type.FP16, queryRows, hsrc, heads, hdst);
                attention.encode(e, heads, cache, layer, seq, attnOutput, shape);
                var tsrc = StridedView.of(0, new long[]{count,H,HD}, new long[]{HD,(long)count*HD,1});
                var tdst = StridedView.of(0, new long[]{count,H,HD}, new long[]{D,HD,1});
                cast.cast(e, Cast.Type.FP16, Cast.Type.FP16, attnOutput, tsrc, outRows, tdst);
            }
        }
    }
