package ifndef.nn.core;

import ifndef.nn.activation.ActivationFunction;
import java.util.Random;

/**
 * A fully-connected (dense) layer.
 * This class encapsulates the weights, biases, and activation function.
 * Its logic is decoupled to support batch-based gradient calculations.
 */
public class DenseLayer implements Layer {

    private final int inputSize;
    private final int outputSize;
    private final ActivationFunction activation;

    private double[][] weights;
    private double[] biases;

    // Caches for backpropagation
    private transient double[] lastInputs;
    private transient double[] lastWeightedSums; // Also known as 'z' or 'pre-activation'

    /**
     * Initializes a new DenseLayer.
     *
     * @param inputSize  The number of neurons in the previous layer.
     * @param outputSize The number of neurons in this layer.
     * @param activation The activation function to be used (can be null for linear).
     */
    public DenseLayer(int inputSize, int outputSize, ActivationFunction activation) {
        this.inputSize = inputSize;
        this.outputSize = outputSize;
        this.activation = activation;

        // Initialize weights and biases
        this.weights = new double[outputSize][inputSize];
        this.biases = new double[outputSize];

        // Use Xavier/Glorot initialization for weights
        Random rand = new Random();
        double variance = Math.sqrt(2.0 / (inputSize + outputSize));
        for (int i = 0; i < outputSize; i++) {
            for (int j = 0; j < inputSize; j++) {
                this.weights[i][j] = rand.nextGaussian() * variance;
            }
            this.biases[i] = 0.0;
        }
    }

    @Override
    public double[] forward(double[] inputs) {
        // Cache inputs for backpropagation
        this.lastInputs = inputs;

        double[] outputs = new double[outputSize];
        this.lastWeightedSums = new double[outputSize];

        for (int i = 0; i < outputSize; i++) {
            double weightedSum = 0.0;
            for (int j = 0; j < inputSize; j++) {
                weightedSum += inputs[j] * weights[i][j];
            }
            weightedSum += biases[i];
            
            this.lastWeightedSums[i] = weightedSum;

            // Apply activation function
            if (activation != null) {
                outputs[i] = activation.value(weightedSum);
            } else {
                outputs[i] = weightedSum; // Linear activation
            }
        }
        return outputs;
    }

    @Override
    public GradientPackage backward(double[] outputGradient) {
        double[] layerGradient = new double[outputSize];
        double[] inputGradient = new double[inputSize];
        double[][] weightGradients = new double[outputSize][inputSize];
        double[] biasGradients = new double[outputSize];

        // 1. Calculate this layer's gradient (delta)
        for (int i = 0; i < outputSize; i++) {
            if (activation != null) {
                layerGradient[i] = outputGradient[i] * activation.derivative(lastWeightedSums[i]);
            } else {
                layerGradient[i] = outputGradient[i]; // dA/dZ = 1 for linear
            }
        }

        // 2. Calculate gradient for the previous layer (input gradient)
        for (int j = 0; j < inputSize; j++) {
            double grad = 0.0;
            for (int i = 0; i < outputSize; i++) {
                grad += layerGradient[i] * weights[i][j];
            }
            inputGradient[j] = grad;
        }

        // 3. Calculate gradients for weights and biases
        for (int i = 0; i < outputSize; i++) {
            for (int j = 0; j < inputSize; j++) {
                weightGradients[i][j] = layerGradient[i] * lastInputs[j];
            }
            biasGradients[i] = layerGradient[i];
        }
        
        // 4. Return all gradients in a package
        return new GradientPackage(weightGradients, biasGradients, inputGradient);
    }

    @Override
    public void applyGradients(GradientPackage gradients, double learningRate) {
        double[][] weightGradients = gradients.getWeightGradients();
        double[] biasGradients = gradients.getBiasGradients();

        // Update weights
        for (int i = 0; i < outputSize; i++) {
            for (int j = 0; j < inputSize; j++) {
                weights[i][j] -= learningRate * weightGradients[i][j];
            }
            // Update biases
            biases[i] -= learningRate * biasGradients[i];
        }
    }
    
    @Override
    public GradientPackage createEmptyGradients() {
        // Create zero-initialized arrays for accumulating gradients
        double[][] weightGradients = new double[outputSize][inputSize];
        double[] biasGradients = new double[outputSize];
        // The input gradient is not accumulated, so its size is arbitrary here
        double[] inputGradient = new double[inputSize]; 
        
        return new GradientPackage(weightGradients, biasGradients, inputGradient);
    }

    @Override
    public int getOutputSize() {
        return outputSize;
    }
}