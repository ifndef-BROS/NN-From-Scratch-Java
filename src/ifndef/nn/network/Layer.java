package ifndef.nn.network;

import java.util.ArrayList;
import java.util.List;

public class Layer {
    public List<Neuron> neurons = new ArrayList<>();

    public Layer(List<Neuron> neurons) {
        this.neurons.addAll(neurons);
    }

    public List<Double> feedForward(List<Double> inputs) {
        List<Double> outputs = new ArrayList<>();
        for (Neuron neuron : neurons) {
            outputs.add(neuron.calculateOutput(inputs));
        }
        return outputs;
    }
}