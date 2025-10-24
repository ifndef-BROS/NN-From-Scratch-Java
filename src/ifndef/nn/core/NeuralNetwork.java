package ifndef.nn.core;

import ifndef.nn.loss.LossFunction;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/**
 * Manages a sequence of layers and orchestrates the forward
 * and backward propagation passes.
 * Implements Serializable to allow the entire network state to be saved.
 */
public class NeuralNetwork implements Serializable {

    // A version ID for serialization to prevent load issues if class changes
    private static final long serialVersionUID = 1L; 

    private final List<Layer> layers = new ArrayList<>();

    /**
     * Adds a layer to the network.
     *
     * @param layer The layer to be added.
     */
    public void add(Layer layer) {
        this.layers.add(layer);
    }

    /**
    * Performs a forward pass through all layers to get a prediction.
    *
    * @param inputs The input data for the network.
    * @return The final output from the last layer.
    */
    public double[] predict(double[] inputs) {
        double[] currentOutput = inputs;

        for (Layer layer : layers) {
            currentOutput = layer.forward(currentOutput);
        }
        
        return currentOutput;
    }

    /**
     * Performs a single training step (forward and backward pass).
     *
     * @param inputs       The training input data.
     * @param targets      The expected (true) output data.
     * @param lossFunction The loss function to calculate error and gradient.
     * @param learningRate The learning rate for weight updates.
     */
    public void train(double[] inputs, double[] targets, LossFunction lossFunction, double learningRate) {
        
        // 1. Forward Pass
        double[] predictions = predict(inputs);
        
        // 2. Calculate Initial Gradient (from the loss function)
        // This is dE/dA for the last layer
        double[] gradient = lossFunction.derivative(predictions, targets);
        
        // 3. Backward Pass
        // Propagate the gradient back through all layers in reverse
        for (int i = layers.size() - 1; i >= 0; i--) {
            gradient = layers.get(i).backward(gradient, learningRate);
        }
    }
}