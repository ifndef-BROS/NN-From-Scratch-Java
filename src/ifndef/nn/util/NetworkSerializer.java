package ifndef.nn.util;

import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;

/**
 * A utility class for saving and loading a trained model.
 * This class encapsulates the serialization logic for the TrainedModel wrapper.
 */
public class NetworkSerializer {

    /**
     * Saves a TrainedModel object to a file.
     *
     * @param model    The TrainedModel object to save.
     * @param filename The name of the file (e.g., "my_model.dat").
     */
    public static void save(TrainedModel model, String filename) {
        try (FileOutputStream fos = new FileOutputStream(filename);
             ObjectOutputStream oos = new ObjectOutputStream(fos)) {
            
            oos.writeObject(model);
            System.out.println("Model successfully saved to " + filename);

        } catch (IOException e) {
            System.err.println("Error saving model: " + e.getMessage());
        }
    }

    /**
     * Loads a TrainedModel object from a file.
     *
     * @param filename The name of the file to load from.
     * @return The loaded TrainedModel object, or null if loading fails.
     */
    public static TrainedModel load(String filename) {
        TrainedModel model = null;
        try (FileInputStream fis = new FileInputStream(filename);
             ObjectInputStream ois = new ObjectInputStream(fis)) {
            
            model = (TrainedModel) ois.readObject();
            System.out.println("Model successfully loaded from " + filename);

        } catch (IOException | ClassNotFoundException e) {
            System.err.println("Error loading model: " + e.getMessage());
        }
        return model;
    }
}