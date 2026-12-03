package org.dynamisengine.gpu.noise;

import com.cognitivedynamics.noisegen.graph.NoiseGraph;
import com.cognitivedynamics.noisegen.graph.NoiseNode;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class GraphProgramTest {
    private final NoiseGraph g = NoiseGraph.create();

    @Test void sharedBranchesEmitOnceAndLongChainsReuseSlots() {
        NoiseNode root = g.perlin();
        for (int i = 0; i < 10_000; i++) root = root.add(root);
        assertEquals(10_001, GraphProgram.compile(root).instructions);
    }

    @Test void slotLimitDependsOnLiveValues() {
        for (int width : new int[]{31, 32}) {
            NoiseNode[] leaves = new NoiseNode[width];
            for (int i = 0; i < width; i++) leaves[i] = g.constant(i);
            NoiseNode left = leaves[0], right = leaves[0];
            for (int i = 1; i < width; i++) {
                left = left.add(leaves[i]);
                right = right.multiply(leaves[i]);
            }
            var root = left.subtract(right);
            // The left result lives alongside all leaves needed later by the right side.
            if (width == 31) assertDoesNotThrow(() -> GraphProgram.compile(root));
            else assertTrue(assertThrows(IllegalArgumentException.class, () -> GraphProgram.compile(root)).getMessage().contains("live values"));
        }
    }

    @Test void rejectsUnsupportedNodesAndNonfiniteFloatParameters() {
        var bad = g.perlin().warp(g.simplex(), 3);
        assertTrue(assertThrows(IllegalArgumentException.class, () -> GraphProgram.compile(g.constant(0).multiply(bad)))
                .getMessage().contains("DomainWarpNode"));
        assertThrows(IllegalArgumentException.class, () -> GraphProgram.compile(g.constant(Double.MAX_VALUE)));
        assertThrows(IllegalArgumentException.class, () -> GraphProgram.compile(g.perlin().frequency(Double.NaN)));
        assertThrows(IllegalArgumentException.class, () -> GraphProgram.compile(g.value().clamp(-1, Double.POSITIVE_INFINITY)));
    }
}
