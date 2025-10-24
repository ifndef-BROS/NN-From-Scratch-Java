package ifndef.nn.training;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.function.Function;

/**
 * Generates and holds a set of DataPoints for a given mathematical function.
 * This class is decoupled from *which* function is used by accepting a
 * Function object in its constructor (Dependency Injection).
 * Implements Serializable to be compatible with DataPoint.
 */
public class Dataset implements Serializable {

    // A version ID for serialization
    private static final long serialVersionUID = 1L;

    private final List<DataPoint> data;
    
    // Marked transient as the function itself (e.g., a lambda)
    // might not be serializable. We only need the data.
    private transient Function<Double, Double> targetFunction;

    /**
     * Constructor that "injects" the target function.
     *
     * @param targetFunction A function that takes a Double and returns a Double.
     */
    public Dataset(Function<Double, Double> targetFunction) {
        this.data = new ArrayList<>();
        this.targetFunction = targetFunction;
    }

    /**
     * Generates a specified number of data samples.
     *
     * @param numSamples The number of data points to create.
     * @param minX       The minimum 'x' value.
     * @param maxX       The maximum 'x' value.
     */
    public void generateData(int numSamples, double minX, double maxX) {
        this.data.clear();
        for (int i = 0; i < numSamples; i++) {
            // Generate a random x within the specified range
            double x = minX + (Math.random() * (maxX - minX));

            // Use the INJECTED function to get the correct 'y'
            double y = this.targetFunction.apply(x);

            // Safety check for functions like log(x) which can return NaN/Infinity
            if (Double.isNaN(y) || Double.isInfinite(y)) {
                i--; // Don't count this sample, try again
                continue;
            }

            // Our network expects arrays, so we wrap x and y
            this.data.add(new DataPoint(new double[]{x}, new double[]{y}));
        }
    }

    /**
     * Shuffles the dataset to ensure random order during training.
     */
    public void shuffle() {
        Collections.shuffle(this.data);
    }

    /**
     * Gets the list of all data points.
     *
     * @return The list of DataPoints.
     */
    public List<DataPoint> getData() {
        return this.data;
    }

    /**
     * Gets the number of samples in the dataset.
     *
     * @return The size of the dataset.
     */
    public int size() {
        return this.data.size();
    }
}