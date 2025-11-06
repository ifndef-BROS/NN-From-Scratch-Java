package ifndef.nn.training;

import ifndef.nn.core.GradientPackage;
import java.util.List;

/**
 * A data structure to hold the results from a single parallel training task.
 * This includes the summed gradients and the total loss for a sub-batch.
 */
public class BatchTaskResult {

    private final List<GradientPackage> gradients;
    private final double batchLoss;

    /**
     * Creates a new result package.
     *
     * @param gradients The sum of all gradients calculated by this task.
     * @param batchLoss The sum of the loss for all samples in this task.
     */
    public BatchTaskResult(List<GradientPackage> gradients, double batchLoss) {
        this.gradients = gradients;
        this.batchLoss = batchLoss;
    }

    // --- Getters ---

    public List<GradientPackage> getGradients() {
        return gradients;
    }

    public double getBatchLoss() {
        return batchLoss;
    }
}