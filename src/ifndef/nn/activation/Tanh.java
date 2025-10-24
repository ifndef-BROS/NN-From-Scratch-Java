package ifndef.nn.activation;

/**
 * Implements the Hyperbolic Tangent (Tanh) activation function.
 * f(x) = (e^x - e^-x) / (e^x + e^-x)
 * Note: Math.tanh(x) is available and used for efficiency.
 */
public class Tanh implements ActivationFunction {

    @Override
    public double value(double x) {
        return Math.tanh(x);
    }

    @Override
    public double derivative(double x) {
        // Derivative is f'(x) = 1 - (tanh(x))^2
        double tanh_x = Math.tanh(x);
        return 1.0 - (tanh_x * tanh_x);
    }
}