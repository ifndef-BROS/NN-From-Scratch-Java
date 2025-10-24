package ifndef.nn.core;

import ifndef.nn.activation.ActivationFunction;
import java.util.Random;

/**
 * A fully-connected (dense) layer.
 * Implements Layer (which is Serializable) to allow saving.
 * This class encapsulates the weights, biases, and activation function
 * for a single layer of the network.
 */
public class DenseLayer implements Layer {

    private final int inputSize;
    private final int outputSize;
    private final ActivationFunction activation;

    private double[][] weights;
    private double[] biases;

    // Caches for backpropagation
    // Marked 'transient' as they are not needed after saving/loading.
    // They are only used during a live training pass.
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
            
            // Cache weighted sum for backpropagation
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
    public double[] backward(double[] outputGradient, double learningRate) {
        double[] layerGradient = new double[outputSize];
        double[] inputGradient = new double[inputSize]; // Gradient to pass to prev layer

        // 1. Calculate this layer's gradient (delta)
        // dE/dZ = dE/dA * dA/dZ
        for (int i = 0; i < outputSize; i++) {
            if (activation != null) {
                layerGradient[i] = outputGradient[i] * activation.derivative(lastWeightedSums[i]);
            } else {
                layerGradient[i] = outputGradient[i]; // dA/dZ = 1 for linear
            }
        }

        // 2. Calculate gradient for the previous layer (input gradient)
        // dE/dA_prev = sum_over_i( dE/dZ_i * dZ_i/dA_prev ) = sum_over_i( layerGradient[i] * weights[i][j] )
        for (int j = 0; j < inputSize; j++) {
            double grad = 0.0;
            for (int i = 0; i < outputSize; i++) {
                grad += layerGradient[i] * weights[i][j];
            }
            inputGradient[j] = grad;
        }

        // 3. Update weights and biases
        // dE/dW_ij = dE/dZ_i * dZ_i/dW_ij = layerGradient[i] * lastInputs[j]
        // dE/dB_i  = dE/dZ_i * dZ_i/dB_i  = layerGradient[i] * 1
        for (int i = 0; i < outputSize; i++) {
            for (int j = 0; j < inputSize; j++) {
                weights[i][j] -= learningRate * layerGradient[i] * lastInputs[j];
            }
            biases[i] -= learningRate * layerGradient[i];
        }

        return inputGradient;
    }

    @Override
    public int getOutputSize() {
        return outputSize;
    }
}