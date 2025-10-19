package ifndef.nn.network;

import java.util.ArrayList;
import java.util.List;

public class NeuralNetwork {
    private final List<Layer> layers;

    public NeuralNetwork(List<Layer> layers) {
        this.layers = layers;
    }

    public List<Layer> getLayers() {
        return this.layers;
    }

    public List<Double> feedForward(List<Double> inputs) {
        List<Double> currentOutputs = new ArrayList<>(inputs);
        for (Layer layer : layers) {
            currentOutputs = layer.feedForward(currentOutputs);
        }
        return currentOutputs;
    }

    public List<Double> predict(List<Double> input) {
        return feedForward(input);
    }
}