package ifndef.nn.core;

import java.io.Serializable;

/**
 * Interface defining the common behavior for all network layers.
 * Extends Serializable to allow network models to be saved.
 */
public interface Layer extends Serializable {

    /**
     * Performs the forward propagation step for this layer.
     *
     * @param inputs The outputs from the previous layer (or the main input).
     * @return The outputs of this layer.
     */
    double[] forward(double[] inputs);

    /**
     * Performs the backward propagation step (backpropagation).
     * Calculates weight/bias gradients and returns the error gradient
     * to be passed to the previous layer.
     *
     * @param outputGradient The error gradient from the next layer.
     * @param learningRate   The learning rate for updating weights.
     * @return The error gradient for the previous layer.
     */
    double[] backward(double[] outputGradient, double learningRate);

    /**
     * Gets the number of output neurons for this layer.
     *
     * @return The number of outputs.
     */
    int getOutputSize();
}