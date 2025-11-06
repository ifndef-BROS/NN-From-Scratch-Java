package ifndef.nn.loss;

import java.io.Serializable;

/**
 * Interface for a loss function (or cost function).
 * Extends Serializable to allow network models to be saved.
 */
public interface LossFunction extends Serializable {

    // A version ID for serialization
    long serialVersionUID = 1L;

    /**
     * Calculates the total loss (error) between the network's
     * predictions and the true target values.
     *
     * @param predictions The array of predicted values from the network.
     * @param targets     The array of true (expected) values.
     * @return The calculated loss (a single double value).
     */
    double compute(double[] predictions, double[] targets);

    /**
     * Calculates the derivative of the loss function with respect
     * to the network's output (predictions).
     * This is the initial gradient for the backpropagation algorithm.
     *
     * @param predictions The array of predicted values.
     * @param targets     The array of true values.
     * @return An array containing the loss gradient (dE/dA).
     */
    double[] derivative(double[] predictions, double[] targets);
}