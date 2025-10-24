package ifndef.nn.core;

import java.io.Serializable;

/**
 * Interface defining the common behavior for all network layers.
 * This contract is designed to support modular, batch-based training.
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
     * Performs the backward propagation step.
     * Calculates weight/bias gradients and returns them, along with the
     * error gradient to be passed to the previous layer.
     *
     * @param outputGradient The error gradient from the next layer.
     * @return A GradientPackage containing this layer's calculated gradients
     * and the new inputGradient for the previous layer.
     */
    GradientPackage backward(double[] outputGradient);

    /**
     * Applies the given (typically averaged) gradients to the layer's weights.
     *
     * @param gradients    The weight/bias gradients to apply.
     * @param learningRate The learning rate.
     */
    void applyGradients(GradientPackage gradients, double learningRate);

    /**
     * Creates an empty gradient package suitable for this layer's dimensions,
     * used for accumulating gradients.
     *
     * @return A zero-initialized GradientPackage.
     */
    GradientPackage createEmptyGradients();

    /**
     * Gets the number of output neurons for this layer.
     *
     * @return The number of outputs.
     */
    int getOutputSize();
}