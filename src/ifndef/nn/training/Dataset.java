package ifndef.nn.training;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.function.Function;

/**
 * Generates and holds a set of DataPoints for a given mathematical function.
 * Now includes methods to get the min/max range of the data for normalization.
 */
public class Dataset implements Serializable {

    private static final long serialVersionUID = 1L;

    private final List<DataPoint> data;
    
    // Marked transient as the function itself is not serializable
    private transient Function<Double, Double> targetFunction;

    // --- NEW: Fields to store data range ---
    private double xMin = Double.POSITIVE_INFINITY;
    private double xMax = Double.NEGATIVE_INFINITY;
    private double yMin = Double.POSITIVE_INFINITY;
    private double yMax = Double.NEGATIVE_INFINITY;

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
     * Creates a new, empty dataset. Used for normalized data.
     */
    public Dataset() {
        this.data = new ArrayList<>();
        this.targetFunction = null;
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
        // Reset min/max
        this.xMin = minX;
        this.xMax = maxX;
        this.yMin = Double.POSITIVE_INFINITY;
        this.yMax = Double.NEGATIVE_INFINITY;

        for (int i = 0; i < numSamples; i++) {
            double x = minX + (Math.random() * (maxX - minX));
            double y = this.targetFunction.apply(x);

            if (Double.isNaN(y) || Double.isInfinite(y)) {
                i--; // Try again
                continue;
            }

            // Update y-range
            if (y < yMin) yMin = y;
            if (y > yMax) yMax = y;

            this.data.add(new DataPoint(new double[]{x}, new double[]{y}));
        }
    }

    /**
     * Manually adds a DataPoint.
     * Used for creating a new dataset of normalized data.
     *
     * @param dp The DataPoint to add.
     */
    public void add(DataPoint dp) {
        this.data.add(dp);
    }

    /**
     * Shuffles the dataset to ensure random order during training.
     */
    public void shuffle() {
        Collections.shuffle(this.data);
    }

    public List<DataPoint> getData() {
        return this.data;
    }

    public int size() {
        return this.data.size();
    }
    
    // --- NEW: Getters for data range ---
    
    public double getXMin() { return xMin; }
    public double getXMax() { return xMax; }
    public double getYMin() { return yMin; }
    public double getYMax() { return yMax; }
}