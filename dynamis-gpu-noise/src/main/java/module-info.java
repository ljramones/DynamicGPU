/**
 * FastNoiseLite noise on the GPU: FastNoiseLite Nouveau's Slang port run on the DynamisGPU compute API. The only
 * DynamisGPU module that depends on fastnoiselitenouveau, as dynamis-gpu-vectrix is the only one depending on Vectrix.
 */
module org.dynamisengine.gpu.noise {
    requires transitive org.dynamisengine.gpu.api;
    requires transitive com.cognitivedynamics.noisegen;
    exports org.dynamisengine.gpu.noise;
}
