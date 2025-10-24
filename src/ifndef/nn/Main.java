package ifndef.nn;

import ifndef.nn.activation.ReLU;
import ifndef.nn.core.DenseLayer;
import ifndef.nn.core.NeuralNetwork;
import ifndef.nn.loss.LossFunction;
import ifndef.nn.loss.MeanSquaredError;
import ifndef.nn.training.Dataset;
import ifndef.nn.training.Trainer;
import ifndef.nn.util.GraphingUtil;
import ifndef.nn.util.NetworkSerializer;
import ifndef.nn.util.TrainedModel;

import java.util.ArrayList;
import java.util.InputMismatchException;
import java.util.List;
import java.util.Scanner;
import java.util.function.Function;

/**
 * Main application class for the Neural Network.
 * Provides a console-based UI for:
 * 1. Training a new network on a selected function.
 * 2. Saving the trained network.
 * 3. Loading a pre-trained network.
 * 4. Interactively testing the network.
 * 5. Generating a graphical plot of network performance.
 */
public class Main {

    private static final Scanner scanner = new Scanner(System.in);
    private static NeuralNetwork network;
    private static FunctionInfo currentFunction; // Holds all metadata

    public static void main(String[] args) {
        while (true) {
            showMainMenu();
            int choice = getUserInput(1, 3);
            
            switch (choice) {
                case 1:
                    trainNewNetwork();
                    break;
                case 2:
                    loadNetwork();
                    break;
                case 3:
                    System.out.println("Exiting. Goodbye!");
                    scanner.close();
                    return;
            }
            
            // If a network is ready (either trained or loaded),
            // go to the testing/graphing menu.
            if (network != null) {
                runPostTrainingMenu();
            }
        }
    }

    /**
     * Displays the main menu options.
     */
    private static void showMainMenu() {
        System.out.println("\n--- Neural Network Main Menu ---");
        System.out.println("1. Train a New Network");
        System.out.println("2. Load a Network");
        System.out.println("3. Exit");
        System.out.print("Please select an option: ");
    }

    /**
     * Guides the user through the process of training a new network.
     */
    private static void trainNewNetwork() {
        // 1. Select Function
        selectFunction();

        // 2. Get Training Parameters (Epochs first)
        int epochs = getDynamicInput("Enter number of epochs (1 - 100,000): ", 1, 100000);
        int numSamples = getDynamicInput("Enter number of samples (1 - 100,000): ", 1, 100000);
        double learningRate = 0.001; // Kept constant for simplicity
        
        // 3. Confirm Training
        System.out.print("Start training? (y/n): ");
        if (!scanner.next().equalsIgnoreCase("y")) {
            System.out.println("Training cancelled.");
            network = null; // Ensure no network is set
            return;
        }

        // 4. Setup and Train
        Dataset dataset = new Dataset(currentFunction.function);
        dataset.generateData(numSamples, currentFunction.minX, currentFunction.maxX);

        network = new NeuralNetwork();
        network.add(new DenseLayer(1, 16, new ReLU()));
        network.add(new DenseLayer(16, 16, new ReLU()));
        network.add(new DenseLayer(16, 1, null)); // Linear output layer

        LossFunction loss = new MeanSquaredError();
        Trainer trainer = new Trainer(network, loss, learningRate);

        System.out.println("Starting training on " + currentFunction.name + "...");
        int printInterval = Math.max(1, epochs / 10); 
        trainer.train(dataset, epochs, printInterval);
        
        // 5. Ask to Save
        System.out.print("Training complete. Save this model? (y/n): ");
        if (scanner.next().equalsIgnoreCase("y")) {
            System.out.print("Enter filename to save (e.g., model.dat): ");
            String filename = scanner.next();
            // Save the new TrainedModel wrapper
            TrainedModel.FunctionInfo info = new TrainedModel.FunctionInfo(
                currentFunction.name, currentFunction.minX, currentFunction.maxX);
            TrainedModel model = new TrainedModel(network, info);
            NetworkSerializer.save(model, filename);
        }
    }

    /**
     * Prompts the user to select a mathematical function.
     */
    private static void selectFunction() {
        System.out.println("\nPlease choose a function to learn:");
        System.out.println("1. f(x) = 2x           (Linear)");
        System.out.println("2. f(x) = x^2          (Quadratic)");
        System.out.println("3. f(x) = log(x)       (Logarithmic)");
        System.out.println("4. f(x) = sin(x)       (Periodic, degrees)");
        System.out.println("5. f(x) = 0.5x + 3     (Linear w/ Bias)");
        System.out.println("6. f(x) = e^x          (Exponential)");
        System.out.print("Select (1-6): ");

        int choice = getUserInput(1, 6);
        currentFunction = getFunctionInfoFromID(choice);
    }

    /**
     * Guides the user through loading a saved network.
     */
    private static void loadNetwork() {
        System.out.print("Enter filename to load (e.g., model.dat): ");
        String filename = scanner.next();
        TrainedModel model = NetworkSerializer.load(filename);
        
        if (model == null) {
            System.out.println("Failed to load model.");
            network = null;
            currentFunction = null;
        } else {
            // Restore both the network AND the function info
            network = model.getNetwork();
            TrainedModel.FunctionInfo info = model.getFunctionInfo();
            // Re-create the full FunctionInfo object from the saved name
            currentFunction = getFunctionInfoFromName(info.getName());
        }
    }

    /**
     * Shows the sub-menu for testing or graphing.
     */
    private static void runPostTrainingMenu() {
        while (network != null) {
            System.out.println("\n--- Model Menu (" + currentFunction.name + ") ---");
            System.out.println("1. Interactively Test");
            System.out.println("2. Generate Performance Graph");
            System.out.println("3. Return to Main Menu");
            System.out.print("Please select an option: ");

            int choice = getUserInput(1, 3);
            switch (choice) {
                case 1:
                    runTestingLoop();
                    break;
                case 2:
                    generateGraph();
                    break;
                case 3:
                    network = null; // Clear network
                    currentFunction = null;
                    return; // Exit this loop
            }
        }
    }

    /**
     * Runs the interactive "Test Input >" loop.
     */
    private static void runTestingLoop() {
        System.out.println("\n--- Interactive Testing ---");
        System.out.println("Enter a number to predict, or 'q' to return.");

        while (true) {
            System.out.print("Test Input > ");
            String input = scanner.next();

            if (input.equalsIgnoreCase("q")) {
                break; // Exit to Post-Training Menu
            }

            try {
                double x = Double.parseDouble(input);
                double[] prediction = network.predict(new double[]{x});
                
                System.out.printf("Network Prediction: %.6f\n", prediction[0]);
                
                // This now works for loaded models
                double expected = currentFunction.function.apply(x);
                System.out.printf("Expected Value:     %.6f\n", expected);

            } catch (NumberFormatException e) {
                System.out.println("Invalid input. Please enter a number or 'q'.");
            }
        }
    }

    /**
     * Generates data and opens the graphing GUI.
     */
    private static void generateGraph() {
        System.out.println("Generating graph data (100,000 points)...");
        int points = 100000; // Plot 100,000 points
        List<Double> xValues = new ArrayList<>();
        List<Double> expected = new ArrayList<>();
        List<Double> predicted = new ArrayList<>();

        // Generate 100,000 evenly spaced points across the function's domain
        double step = (currentFunction.maxX - currentFunction.minX) / (points - 1);
        for (int i = 0; i < points; i++) {
            double x = currentFunction.minX + (i * step);
            double yTrue = currentFunction.function.apply(x);
            double yPred = network.predict(new double[]{x})[0];

            // Add data to lists
            xValues.add(x);
            expected.add(yTrue);
            predicted.add(yPred);
        }

        // Launch the graph window
        String title = "Performance on: " + currentFunction.name;
        GraphingUtil.plot(xValues, expected, predicted, title);
    }

    // --- HELPER METHODS AND CLASSES ---

    /**
     * A helper method to robustly get integer input within a range.
     */
    private static int getUserInput(int min, int max) {
        int choice = -1;
        while (choice < min || choice > max) {
            try {
                choice = scanner.nextInt();
                if (choice < min || choice > max) {
                    System.out.print("Invalid choice. Please enter a number between " + min + " and " + max + ": ");
                }
            } catch (InputMismatchException e) {
                System.out.print("Invalid input. Please enter a number: ");
                scanner.next(); // Clear the bad input
            }
        }
        return choice;
    }

    /**
     * A helper for getting dynamic training parameters.
     */
    private static int getDynamicInput(String prompt, int min, int max) {
        System.out.print(prompt);
        return getUserInput(min, max);
    }

    /**
     * Factory method to get a FunctionInfo object from a choice ID.
     */
    private static FunctionInfo getFunctionInfoFromID(int choice) {
        switch (choice) {
            case 1: return new FunctionInfo("f(x) = 2x", x -> 2.0 * x, -10.0, 10.0);
            case 2: return new FunctionInfo("f(x) = x^2", x -> x * x, -5.0, 5.0);
            case 3: return new FunctionInfo("f(x) = log(x)", Math::log, 0.1, 10.0);
            case 4: // CHANGED: Now uses degrees and a wider range
                return new FunctionInfo("f(x) = sin(x) (degrees)", x -> Math.sin(Math.toRadians(x)), -720.0, 720.0);
            case 5: return new FunctionInfo("f(x) = 0.5x + 3", x -> 0.5 * x + 3.0, -20.0, 20.0);
            case 6: return new FunctionInfo("f(x) = e^x", Math::exp, 0.0, 5.0); 
            default: throw new IllegalArgumentException("Invalid choice");
        }
    }

    /**
     * Factory method to re-create a FunctionInfo object from a saved name.
     */
    private static FunctionInfo getFunctionInfoFromName(String name) {
        switch (name) {
            case "f(x) = 2x":       return getFunctionInfoFromID(1);
            case "f(x) = x^2":      return getFunctionInfoFromID(2);
            case "f(x) = log(x)":     return getFunctionInfoFromID(3);
            case "f(x) = sin(x)":       // Handles old radian models
            case "f(x) = sin(x) (degrees)": // Handles new degree models
                return getFunctionInfoFromID(4);
            case "f(x) = 0.5x + 3": return getFunctionInfoFromID(5);
            case "f(x) = e^x":      return getFunctionInfoFromID(6);
            default: // Fallback for unknown
                return new FunctionInfo("Unknown Function", x -> Double.NaN, -10, 10);
        }
    }

    /**
     * A private helper class to store all info about a function.
     */
    private static class FunctionInfo {
        final String name;
        final Function<Double, Double> function; // The actual lambda
        final double minX;
        final double maxX;

        FunctionInfo(String name, Function<Double, Double> function, double minX, double maxX) {
            this.name = name;
            this.function = function;
            this.minX = minX;
            this.maxX = maxX;
        }
    }
}