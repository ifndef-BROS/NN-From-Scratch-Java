package ifndef.nn.training;

import ifndef.nn.core.GradientPackage;
import ifndef.nn.core.NeuralNetwork;
import ifndef.nn.loss.LossFunction;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Manages the multi-threaded, mini-batch training loop.
 * This class uses an ExecutorService to parallelize gradient calculations,
 * leading to significantly faster training.
 */
public class Trainer {

    private final NeuralNetwork network;
    private final LossFunction lossFunction;
    private final double learningRate;
    private final int numThreads;
    private final ExecutorService threadPool;

    /**
     * Initializes a new multi-threaded Trainer.
     *
     * @param network      The NeuralNetwork instance to train.
     * @param lossFunction The LossFunction to use for calculating error.
     * @param learningRate The step size for gradient descent.
     */
    public Trainer(NeuralNetwork network, LossFunction lossFunction, double learningRate) {
        this.network = network;
        this.lossFunction = lossFunction;
        this.learningRate = learningRate;
        
        // Use all available processor cores for training
        this.numThreads = Runtime.getRuntime().availableProcessors();
        this.threadPool = Executors.newFixedThreadPool(this.numThreads);
        System.out.println("Trainer initialized with " + this.numThreads + " threads.");
    }

    /**
     * Trains the network on a given dataset for a specified number of epochs.
     *
     * @param dataset   The Dataset containing training data.
     * @param epochs    The number of times to iterate over the entire dataset.
     * @param batchSize The number of samples to process before one weight update.
     * @param printInterval The interval for printing loss updates.
     */
    public void train(Dataset dataset, int epochs, int batchSize, int printInterval) {
        
        List<DataPoint> data = dataset.getData();
        int numBatches = (int) Math.ceil((double) data.size() / batchSize);

        for (int epoch = 1; epoch <= epochs; epoch++) {
            dataset.shuffle();
            double totalLoss = 0.0;

            for (int b = 0; b < numBatches; b++) {
                // 1. Get the current mini-batch
                int from = b * batchSize;
                int to = Math.min(from + batchSize, data.size());
                List<DataPoint> miniBatch = data.subList(from, to);
                int miniBatchSize = miniBatch.size();

                // 2. Process the batch in parallel
                try {
                    // Create an accumulator for all gradients in this batch
                    List<GradientPackage> totalGradients = network.createEmptyGradientsList();
                    
                    // Split the mini-batch among threads
                    List<Future<BatchTaskResult>> futures = new ArrayList<>();
                    int subBatchSize = (int) Math.ceil((double) miniBatchSize / numThreads);

                    for (int t = 0; t < numThreads; t++) {
                        int tFrom = t * subBatchSize;
                        int tTo = Math.min(tFrom + subBatchSize, miniBatchSize);
                        if (tFrom < tTo) {
                            List<DataPoint> subBatch = miniBatch.subList(tFrom, tTo);
                            BatchTask task = new BatchTask(network, lossFunction, subBatch);
                            futures.add(threadPool.submit(task));
                        }
                    }

                    // 3. Collect and sum gradients and loss from all threads
                    double batchLoss = 0.0;
                    for (Future<BatchTaskResult> future : futures) {
                        BatchTaskResult result = future.get(); // Blocks until thread is done
                        batchLoss += result.getBatchLoss();
                        List<GradientPackage> threadGradients = result.getGradients();
                        
                        // Add this thread's gradients to the total accumulator
                        for (int i = 0; i < totalGradients.size(); i++) {
                            totalGradients.get(i).add(threadGradients.get(i));
                        }
                    }

                    // 4. Average the gradients and apply the update
                    for (GradientPackage grad : totalGradients) {
                        // Average weight gradients
                        for (double[] row : grad.getWeightGradients()) {
                            for (int j = 0; j < row.length; j++) {
                                row[j] /= miniBatchSize;
                            }
                        }
                        // Average bias gradients
                        for (int i = 0; i < grad.getBiasGradients().length; i++) {
                            grad.getBiasGradients()[i] /= miniBatchSize;
                        }
                    }
                    
                    // Apply the single, averaged update
                    network.applyGradients(totalGradients, learningRate);
                    
                    totalLoss += batchLoss;

                } catch (Exception e) {
                    System.err.println("Error during multi-threaded training: " + e.getMessage());
                    e.printStackTrace();
                }
            } // end of batch loop

            // Print average loss for this epoch
            if (epoch % printInterval == 0 || epoch == epochs) {
                double averageLoss = totalLoss / data.size();
                System.out.printf("Epoch: %d/%d, Average Loss: %.8f\n", epoch, epochs, averageLoss);
            }
        } // end of epoch loop
        
        System.out.println("Training finished.");
    }
    
    /**
     * Shuts down the thread pool. Call this when training is permanently finished.
     */
    public void shutdown() {
        this.threadPool.shutdown();
    }
}