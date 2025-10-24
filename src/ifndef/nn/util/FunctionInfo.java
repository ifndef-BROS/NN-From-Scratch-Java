package ifndef.nn.util;

import java.io.Serializable;
import java.util.function.Function;

/**
 * A serializable data structure to store all metadata about a function.
 * The function logic (lambda) is marked transient as it cannot be
 * reliably serialized and must be reconstructed on load.
 */
public class FunctionInfo implements Serializable {

    private static final long serialVersionUID = 1L;

    // --- Serialized fields ---
    public final String name;
    public final double minX;
    public final double maxX;
    
    /**
     * Flag to determine if normalization should be applied for this function.
     * True for complex, non-linear functions (log, sin, exp).
     * False for simple functions to allow extrapolation (linear, quadratic).
     */
    public final boolean shouldNormalize;
    
    // --- Transient field ---
    public transient Function<Double, Double> function;

    /**
     * Creates a new FunctionInfo object.
     *
     * @param name            The display name of the function.
     * @param function        The lambda expression for the function.
     * @param minX            The default minimum X for training/graphing.
     * @param maxX            The default maximum X for training/graphing.
     * @param shouldNormalize True if normalization should be used.
     */
    public FunctionInfo(String name, Function<Double, Double> function, 
                        double minX, double maxX, boolean shouldNormalize) {
        this.name = name;
        this.function = function;
        this.minX = minX;
        this.maxX = maxX;
        this.shouldNormalize = shouldNormalize;
    }
}