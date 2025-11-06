package ifndef.nn.util;

import ifndef.nn.core.NeuralNetwork;
import java.io.Serializable;

/**
 * A wrapper class that bundles a trained NeuralNetwork with all
 * necessary metadata for its use:
 * - The FunctionInfo (name, range, normalization flag).
 * - The normalizers (if they were used).
 */
public class TrainedModel implements Serializable {

    private static final long serialVersionUID = 2L; 

    private final NeuralNetwork network;
    private final FunctionInfo functionInfo;
    
    // Normalizers are nullable; they only exist if functionInfo.shouldNormalize is true
    private final DataNormalizer inputNormalizer;
    private final DataNormalizer outputNormalizer;

    /**
     * Creates a new TrainedModel package.
     *
     * @param network          The trained NeuralNetwork.
     * @param functionInfo     The FunctionInfo object describing the target function.
     * @param inputNormalizer  The normalizer used for the input data (x), or null.
     * @param outputNormalizer The normalizer used for the output data (y), or null.
     */
    public TrainedModel(NeuralNetwork network, FunctionInfo functionInfo,
                        DataNormalizer inputNormalizer, DataNormalizer outputNormalizer) {
        this.network = network;
        this.functionInfo = functionInfo;
        this.inputNormalizer = inputNormalizer;
        this.outputNormalizer = outputNormalizer;
    }

    // --- Getters ---

    public NeuralNetwork getNetwork() {
        return network;
    }

    public FunctionInfo getFunctionInfo() {
        return functionInfo;
    }

    public DataNormalizer getInputNormalizer() {
        return inputNormalizer;
    }

    public DataNormalizer getOutputNormalizer() {
        return outputNormalizer;
    }
}