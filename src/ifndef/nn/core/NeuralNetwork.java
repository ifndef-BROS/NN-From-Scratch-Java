package ifndef.nn.core;

import ifndef.nn.loss.LossFunction;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/**
 * Manages a sequence of layers.
 * This class orchestrates the forward and backward passes, and applies
 * averaged gradients provided by the Trainer.
 */
public class NeuralNetwork implements Serializable {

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
     * Performs a full backward pass for a single data sample.
     *
     * @param lossGradient The initial error gradient from the loss function.
     * @return A list of GradientPackages, one for each layer.
     */
    public List<GradientPackage> backward(double[] lossGradient) {
        List<GradientPackage> allGradients = new ArrayList<>();
        double[] currentGradient = lossGradient;

        for (int i = layers.size() - 1; i >= 0; i--) {
            GradientPackage layerGrads = layers.get(i).backward(currentGradient);
            allGradients.add(0, layerGrads); // Add in forward order
            currentGradient = layerGrads.getInputGradient();
        }
        
        return allGradients;
    }

    /**
     * Applies a list of averaged gradients to all layers in the network.
     *
     * @param averagedGradients The list of averaged gradients for each layer.
     * @param learningRate      The learning rate.
     */
    public void applyGradients(List<GradientPackage> averagedGradients, double learningRate) {
        if (averagedGradients.size() != layers.size()) {
            throw new IllegalArgumentException("Gradient list size must match layer count.");
        }
        
        for (int i = 0; i < layers.size(); i++) {
            layers.get(i).applyGradients(averagedGradients.get(i), learningRate);
        }
    }

    /**
     * Creates a list of empty, zero-initialized gradient packages.
     * Used by the Trainer to create an accumulator for the batch.
     *
     * @return A list of empty GradientPackages.
     */
    public List<GradientPackage> createEmptyGradientsList() {
        List<GradientPackage> list = new ArrayList<>();
        for (Layer layer : layers) {
            list.add(layer.createEmptyGradients());
        }
        return list;
    }
}