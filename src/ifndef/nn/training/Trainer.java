package ifndef.nn.training;

import ifndef.nn.core.NeuralNetwork;
import ifndef.nn.loss.LossFunction;
import java.util.List;

/**
 * Manages the training loop for the neural network.
 * This class demonstrates the Single Responsibility Principle, separating the
 * training algorithm from the network's structure.
 */
public class Trainer {

    private final NeuralNetwork network;
    private final LossFunction lossFunction;
    private final double learningRate;

    /**
     * Initializes a new Trainer.
     *
     * @param network      The NeuralNetwork instance to train.
     * @param lossFunction The LossFunction to use for calculating error.
     * @param learningRate The step size for gradient descent.
     */
    public Trainer(NeuralNetwork network, LossFunction lossFunction, double learningRate) {
        this.network = network;
        this.lossFunction = lossFunction;
        this.learningRate = learningRate;
    }

    /**
     * Trains the network on a given dataset for a specified number of epochs.
     *
     * @param dataset   The Dataset containing training data.
     * @param epochs    The number of times to iterate over the entire dataset.
     * @param printEpochInterval The interval for printing loss updates (e.g., print every 10 epochs).
     */
    public void train(Dataset dataset, int epochs, int printEpochInterval) {
        
        // Ensure interval is at least 1 to avoid division by zero or no prints
        int interval = Math.max(1, printEpochInterval);

        for (int epoch = 1; epoch <= epochs; epoch++) {
            
            // Shuffle data for each epoch for better training
            dataset.shuffle();
            List<DataPoint> dataPoints = dataset.getData();
            double totalLoss = 0.0;

            // Iterate over each data point
            for (DataPoint dp : dataPoints) {
                double[] inputs = dp.getInputs();
                double[] targets = dp.getTargets();

                // 1. Perform a single training step (forward + backward pass)
                network.train(inputs, targets, lossFunction, learningRate);
                
                // 2. Calculate the loss for this sample (for reporting)
                double[] predictions = network.predict(inputs);
                totalLoss += lossFunction.compute(predictions, targets);
            }

            // Print average loss for this epoch
            if (epoch % interval == 0 || epoch == epochs) {
                double averageLoss = totalLoss / dataset.size();
                System.out.printf("Epoch: %d/%d, Average Loss: %.8f\n", epoch, epochs, averageLoss);
            }
        }
        System.out.println("Training finished.");
    }
}