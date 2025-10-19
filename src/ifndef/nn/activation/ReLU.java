package ifndef.nn.activation;

public class ReLU implements ActivationFunction {
    @Override
    public double activate(double input) {
        return Math.max(0, input);
    }

    @Override
    public double derivative(double activatedOutput) {
        return activatedOutput > 0 ? 1 : 0;
    }
}