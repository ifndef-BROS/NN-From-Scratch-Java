package ifndef.nn.activation;

public interface ActivationFunction {
    double activate(double input);
    double derivative(double activatedOutput);
}