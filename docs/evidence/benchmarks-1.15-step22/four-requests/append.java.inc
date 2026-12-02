    PagedKvCache.Sequence forkForTest(PagedKvCache.Sequence prefix) { return cache.fork(prefix); }

    float[][] decodeFour(PagedKvCache.Sequence prefix, List<PagedKvCache.Sequence> requests,
            int[] ids, SharedModelAttention kernel, boolean candidate) {
        if (requests.size() != 4 || ids.length != 4 || prefix.tokens() != 32768)
            throw new IllegalArgumentException("Expected four requests on a 32K prefix");
        int batch = requests.size();
        var input = ByteBuffer.allocate(2 * D * batch).order(ByteOrder.LITTLE_ENDIAN);
        var pos = ByteBuffer.allocate(4 * batch).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < batch; ++i) {
            for (float value : file.embedding(ids[i])) input.putShort(Float.floatToFloat16(value));
            pos.putInt(requests.get(i).tokens());
        }
        try (var e = device.encoder()) {
            try (var dst = x0.slice(0, input.capacity()); var p = positions.slice(0, pos.capacity())) {
                e.upload(dst, input.array()).upload(p, pos.array());
            }
            for (var seq : requests) cache.reserve(e, seq, 1);
            var errors = e.batchErrors(layers.length * 2);
            for (int i = 0; i < layers.length; ++i)
                layerFour(e, prefix, requests, i, batch, i % 2 == 0 ? x0 : x1,
                        i % 2 == 0 ? x1 : x0, errors, kernel, candidate);
            var reads = new GpuReadback[batch];
            for (int i = 0; i < batch; ++i) {
                try (var row = x0.slice(2L * D * i, 2L * D)) {
                    norms.encode(e, Norms.Kind.RMS, row, null, null, finalNorm, null, norm, Norms.Shape.of(1, D, epsilon));
                }
                project(e, norm, head, logits, 1, Epilogue.NONE, null, null);
                reads[i] = e.download(logits);
            }
            float[][] result = new float[batch][];
            try (var submission = device.queue().submit(e)) {
                await(submission);
                for (int i = 0; i < batch; ++i) {
                    result[i] = new float[VOCAB];
                    ByteBuffer.wrap(reads[i].bytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(result[i]);
                }
            }
            return result;
        }
    }
