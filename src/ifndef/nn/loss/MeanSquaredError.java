package ifndef.nn.loss;

/**
 * Implements the Mean Squared Error (MSE) loss function.
 * Loss = (1/n) * sum( (prediction[i] - target[i])^2 )
 * Derivative = (2/n) * (prediction[i] - target[i])
 */
public class MeanSquaredError implements LossFunction {

    // A version ID for serialization
    private static final long serialVersionUID = 1L;

    /**
     * Calculates the mean squared error.
     *
     * @param predictions The array of predicted values from the network.
     * @param targets     The array of true (expected) values.
     * @return The mean squared error.
     */
    @Override
    public double compute(double[] predictions, double[] targets) {
        if (predictions.length != targets.length) {
            throw new IllegalArgumentException("Predictions and targets must have the same length.");
        }

        double sumOfSquares = 0.0;
        for (int i = 0; i < predictions.length; i++) {
            double error = predictions[i] - targets[i];
            sumOfSquares += (error * error);
        }

        // Return the mean
        return sumOfSquares / predictions.length;
    }

    /**
     * Calculates the derivative of the MSE loss.
     * This is the starting gradient for backpropagation.
     *
     * @param predictions The array of predicted values.
     * @param targets     The array of true values.
     * @return An array containing the loss gradient.
     */
    @Override
    public double[] derivative(double[] predictions, double[] targets) {
        if (predictions.length != targets.length) {
            throw new IllegalArgumentException("Predictions and targets must have the same length.");
        }

        double[] gradient = new double[predictions.length];
        double n = predictions.length;

        for (int i = 0; i < predictions.length; i++) {
            // Derivative of MSE is 2 * (pred - target) / n
            gradient[i] = (2.0 / n) * (predictions[i] - targets[i]);
        }

        return gradient;
    }
}