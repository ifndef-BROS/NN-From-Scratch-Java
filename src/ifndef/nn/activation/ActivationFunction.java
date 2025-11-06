package ifndef.nn.activation;

import java.io.Serializable;

/**
 * Defines the contract for an activation function.
 * Extends Serializable to allow network models to be saved.
 */
public interface ActivationFunction extends Serializable {

    /**
     * Computes the forward pass value of the function.
     *
     * @param x The input value (weighted sum).
     * @return The activated value.
     */
    double value(double x);

    /**
     * Computes the derivative of the function.
     * This is required for backpropagation.
     *
     * @param x The input value (weighted sum).
     * @return The derivative of the function at x.
     */
    double derivative(double x);
}