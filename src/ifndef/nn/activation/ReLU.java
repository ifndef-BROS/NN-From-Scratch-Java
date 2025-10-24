package ifndef.nn.activation;

/**
 * Implements the ReLU (Rectified Linear Unit) activation function.
 * f(x) = max(0, x)
 */
public class ReLU implements ActivationFunction {

    @Override
    public double value(double x) {
        // Returns x if x is positive, otherwise returns 0.
        return Math.max(0, x);
    }

    @Override
    public double derivative(double x) {
        // Derivative is 1 if x > 0, otherwise it's 0.
        return (x > 0) ? 1.0 : 0.0;
    }
}