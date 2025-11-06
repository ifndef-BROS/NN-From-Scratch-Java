package ifndef.nn.core;

/**
 * A data structure to hold the calculated gradients for a single layer.
 * This is used to transfer gradient information during backpropagation
 * in a batch-based training system.
 */
public class GradientPackage {

    private final double[][] weightGradients;
    private final double[] biasGradients;
    
    // This is the error gradient to be passed to the *previous* layer
    private final double[] inputGradient; 

    /**
     * Creates a new gradient package.
     *
     * @param weightGradients The gradients for the layer's weights.
     * @param biasGradients   The gradients for the layer's biases.
     * @param inputGradient   The error gradient for the previous layer.
     */
    public GradientPackage(double[][] weightGradients, double[] biasGradients, double[] inputGradient) {
        this.weightGradients = weightGradients;
        this.biasGradients = biasGradients;
        this.inputGradient = inputGradient;
    }

    // --- Getters ---

    public double[][] getWeightGradients() {
        return weightGradients;
    }

    public double[] getBiasGradients() {
        return biasGradients;
    }

    public double[] getInputGradient() {
        return inputGradient;
    }
    
    /**
     * Adds the gradients from another package to this one.
     * This is used to accumulate gradients from multiple samples in a batch.
     *
     * @param other The other GradientPackage to add.
     */
    public void add(GradientPackage other) {
        // Add weight gradients
        for (int i = 0; i < this.weightGradients.length; i++) {
            for (int j = 0; j < this.weightGradients[i].length; j++) {
                this.weightGradients[i][j] += other.weightGradients[i][j];
            }
        }
        
        // Add bias gradients
        for (int i = 0; i < this.biasGradients.length; i++) {
            this.biasGradients[i] += other.biasGradients[i];
        }
        
        // Note: inputGradient is not accumulated as it's passed back, not applied.
    }
}