package ifndef.nn.factory;

import ifndef.nn.activation.ActivationFunction;
import ifndef.nn.network.Layer;
import ifndef.nn.network.Neuron;
import java.util.ArrayList;
import java.util.List;

public class LayerFactory {
    public static Layer createLayer(int numberOfNeurons, int numberOfInputsPerNeuron, ActivationFunction activationFunction) {
        List<Neuron> neurons = new ArrayList<>();
        for (int i = 0; i < numberOfNeurons; i++) {
            neurons.add(new Neuron(numberOfInputsPerNeuron, activationFunction));
        }
        return new Layer(neurons);
    }
}