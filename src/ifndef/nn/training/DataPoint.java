package ifndef.nn.training;

import java.io.Serializable;

/**
 * A simple data structure to hold a single training example,
 * consisting of an input array and its corresponding target (expected) output array.
 * Implements Serializable to be compatible with Dataset.
 */
public class DataPoint implements Serializable {

    // A version ID for serialization
    private static final long serialVersionUID = 1L;

    private final double[] inputs;
    private final double[] targets;

    /**
     * Creates a new DataPoint.
     *
     * @param inputs  The input features for the network.
     * @param targets The expected output (labels) for this input.
     */
    public DataPoint(double[] inputs, double[] targets) {
        this.inputs = inputs;
        this.targets = targets;
    }

    /**
    * Gets the input array.
    *
    * @return The inputs.
    */
    public double[] getInputs() {
        return inputs;
    }

    /**
    * Gets the target output array.
    *
    * @return The targets.
    */
    public double[] getTargets() {
        return targets;
    }
}