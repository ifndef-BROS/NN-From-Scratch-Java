package ifndef.nn.network;

import ifndef.nn.activation.ActivationFunction;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class Neuron {
    public List<Double> weights;
    public double bias;
    public double output;
    public double delta;
    private final ActivationFunction activationFunction;
    private double activationInput; // Store pre-activation value for derivative calculation

    public Neuron(int numberOfInputs, ActivationFunction activationFunction) {
        this.activationFunction = activationFunction;
        this.bias = new Random().nextDouble() - 0.5; // Random bias between -0.5 and 0.5
        this.weights = new ArrayList<>();
        for (int i = 0; i < numberOfInputs; i++) {
            weights.add(new Random().nextDouble() - 0.5); // Random weights
        }
    }

    public double calculateOutput(List<Double> inputs) {
        activationInput = bias;
        for (int i = 0; i < weights.size(); i++) {
            activationInput += weights.get(i) * inputs.get(i);
        }
        output = activationFunction.activate(activationInput);
        return output;
    }

    public double getActivationDerivative() {
        return activationFunction.derivative(output);
    }
}