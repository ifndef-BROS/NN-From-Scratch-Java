package ifndef.nn.activation;

public class Sigmoid implements ActivationFunction {
    @Override
    public double activate(double input) {
        return 1.0 / (1.0 + Math.exp(-input));
    }

    @Override
    public double derivative(double activatedOutput) {
        // activatedOutput is the result of activate(input)
        return activatedOutput * (1.0 - activatedOutput);
    }
}