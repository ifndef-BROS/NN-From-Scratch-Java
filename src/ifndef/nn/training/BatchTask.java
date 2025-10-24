package ifndef.nn.training;

import ifndef.nn.core.GradientPackage;
import ifndef.nn.core.NeuralNetwork;
import ifndef.nn.loss.LossFunction;

import java.util.List;
import java.util.concurrent.Callable;

/**
 * A Callable task that processes a "sub-batch" of data on a single thread.
 * It performs the forward and backward pass for its assigned samples,
 * sums their gradients, and returns the result.
 */
public class BatchTask implements Callable<BatchTaskResult> {

    private final NeuralNetwork network;
    private final LossFunction lossFunction;
    private final List<DataPoint> subBatch;

    /**
     * Creates a new training task.
     *
     * @param network      A reference to the shared NeuralNetwork.
     * @param lossFunction A reference to the shared LossFunction.
     * @param subBatch     The subset of data this thread is responsible for.
     */
    public BatchTask(NeuralNetwork network, LossFunction lossFunction, List<DataPoint> subBatch) {
        this.network = network;
        this.lossFunction = lossFunction;
        this.subBatch = subBatch;
    }

    @Override
    public BatchTaskResult call() throws Exception {
        // Create an accumulator for this thread's gradients
        List<GradientPackage> totalGradients = network.createEmptyGradientsList();
        double totalLoss = 0.0;

        for (DataPoint dp : subBatch) {
            // 1. Forward pass
            double[] predictions = network.predict(dp.getInputs());

            // 2. Calculate loss and its derivative
            totalLoss += lossFunction.compute(predictions, dp.getTargets());
            double[] lossGradient = lossFunction.derivative(predictions, dp.getTargets());

            // 3. Backward pass
            List<GradientPackage> sampleGradients = network.backward(lossGradient);

            // 4. Add this sample's gradients to the thread's total accumulator
            for (int i = 0; i < totalGradients.size(); i++) {
                totalGradients.get(i).add(sampleGradients.get(i));
            }
        }

        // Return the summed gradients and loss for this sub-batch
        return new BatchTaskResult(totalGradients, totalLoss);
    }
}