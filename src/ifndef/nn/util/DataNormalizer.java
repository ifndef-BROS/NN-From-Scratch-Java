package ifndef.nn.util;

import java.io.Serializable;

/**
 * Handles the normalization and de-normalization of data.
 * This scales data to a standard range (like -1 to 1) for
 * more stable and effective network training.
 * Implements Serializable so it can be saved with the model.
 */
public class DataNormalizer implements Serializable {

    private static final long serialVersionUID = 1L;

    // The original data range
    private final double dataMin;
    private final double dataMax;

    // The target normalized range
    private final double normalizedMin;
    private final double normalizedMax;

    /**
     * Creates a new DataNormalizer.
     *
     * @param dataMin The minimum value of the original data.
     * @param dataMax The maximum value of the original data.
     */
    public DataNormalizer(double dataMin, double dataMax) {
        this.dataMin = dataMin;
        this.dataMax = dataMax;
        
        // Standard normalized range: [-1, 1]
        this.normalizedMin = -1.0;
        this.normalizedMax = 1.0;
    }

    /**
     * Normalizes a value from the original range to the target range.
     *
     * @param value The value in the original data range.
     * @return The corresponding value in the normalized range.
     */
    public double normalize(double value) {
        // Handle case where max == min to avoid division by zero
        if (dataMax - dataMin == 0) {
            return (normalizedMin + normalizedMax) / 2.0;
        }
        
        // Linear scaling formula (Min-Max Normalization)
        return normalizedMin + (value - dataMin) * (normalizedMax - normalizedMin) / (dataMax - dataMin);
    }

    /**
     * De-normalizes a value from the target range back to the original range.
     *
     * @param value The value in the normalized range.
     * @return The corresponding value in the original data range.
     */
    public double denormalize(double value) {
        // Handle case where max == min
        if (normalizedMax - normalizedMin == 0) {
            return dataMin;
        }
        
        // Reverse linear scaling formula
        return dataMin + (value - normalizedMin) * (dataMax - dataMin) / (normalizedMax - normalizedMin);
    }
}