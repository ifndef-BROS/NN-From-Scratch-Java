package ifndef.nn.util;

import ifndef.nn.core.NeuralNetwork;
import java.io.Serializable;
import java.util.function.Function;

/**
 * A wrapper class that bundles a trained NeuralNetwork with information
 * about the function it was trained on. This allows us to
 * save and load the network along with its original context.
 */
public class TrainedModel implements Serializable {

    private static final long serialVersionUID = 1L;

    private final NeuralNetwork network;
    private final FunctionInfo functionInfo;

    /**
     * Creates a new TrainedModel package.
     *
     * @param network      The trained NeuralNetwork.
     * @param functionInfo The FunctionInfo object describing the target function.
     */
    public TrainedModel(NeuralNetwork network, FunctionInfo functionInfo) {
        this.network = network;
        this.functionInfo = functionInfo;
    }

    /**
     * Gets the trained NeuralNetwork.
     *
     * @return The NeuralNetwork.
     */
    public NeuralNetwork getNetwork() {
        return network;
    }

    /**
     * Gets the information about the function.
     *
     * @return The FunctionInfo.
     */
    public FunctionInfo getFunctionInfo() {
        return functionInfo;
    }

    /**
     * A simple, serializable inner class to store function metadata.
     * We use this instead of the one in Main to keep utilities separate.
     */
    public static class FunctionInfo implements Serializable {
        private static final long serialVersionUID = 1L;
        
        final String name;
        final double minX;
        final double maxX;
        
        // We cannot serialize the lambda function itself.
        // We will re-create it in Main based on the 'name'.

        public FunctionInfo(String name, double minX, double maxX) {
            this.name = name;
            this.minX = minX;
            this.maxX = maxX;
        }

        public String getName() {
            return name;
        }
    }
}