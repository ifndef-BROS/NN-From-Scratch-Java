# Neural Network from Scratch in Java:
 - This project is a complete implementation of a feedforward neural network built from the ground up in pure Java. It is designed to demonstrate the principles of function approximation, a core capability of neural networks. The training process is accelerated using multithreading to leverage modern multi-core processors.

## Project Goal:
The primary goal is to showcase how a neural network can learn to approximate various mathematical functions. The project runs experiments on three types of functions:
- Linear: y = 2x
- Quadratic: y = x^2
- Exponential: y = e^x
For each function, it trains networks with different architectures (e.g., one hidden layer vs. two) to demonstrate how network size and complexity can affect learning accuracy and performance.

## Key Features:
- Built Purely in Java: No external machine learning libraries like TensorFlow or PyTorch. All components, including neurons, layers, and backpropagation, are implemented from scratch.
- Multithreaded Training: Uses a ThreadPool and Java's ExecutorService to parallelize the gradient calculations for each mini-batch, significantly speeding up the training process.
- Function Approximation: Successfully learns to approximate linear, quadratic, and exponential functions.
- Clean Architecture with Design Patterns: Employs standard software design patterns for a flexible, maintainable, and understandable codebase:
- Strategy Pattern: For interchangeable activation functions (ReLU, Sigmoid).
- Factory Pattern: To encapsulate the logic of creating network layers.
- Observer Pattern: To report training progress without coupling the Trainer to the ConsoleLogger.
- Organized Package Structure: Code is logically separated into network, activation, factory, and training packages.


## How to Compile and Run:

  - ### Prerequisites:
-Java Development Kit (JDK) 17 or later.

  - ### Steps:

    - #### Compile the Code:
      - Open your terminal, navigate to the root directory of the project (the one containing the src folder), and run the following command. This will compile all .java files and place the .class files in a bin directory.
      - javac -d bin src/ifndefbros/neuralnetwork/*.java src/ifndefbros/neuralnetwork/*/*.java

    - #### Run the Main Application:
      - Execute the compiled code using the following command. The -cp bin flag tells Java to look for the compiled classes in the bin directory.
      - java -cp bin ifndefbros.neuralnetwork.Main

You will see the output of the training process for each function and architecture, followed by a summary of the network's predictive accuracy.

## Project Structure:
The project follows a clean package-by-feature structure.
- ./
- └── src/
-     └── ifndefbros/
-         └── neuralnetwork/
-             ├── Main.java               # Entry point, orchestrates the experiments.
-             ├── activation/             # (Strategy Pattern) Activation functions.
-             │   ├── ActivationFunction.java
-             │   ├── ReLU.java
-             │   └── Sigmoid.java
-             ├── factory/                # (Factory Pattern) Creates network layers.
-             │   └── LayerFactory.java
-             ├── network/                # Core components of the neural network.
-             │   ├── Layer.java
-             │   ├── Neuron.java
-             │   └── NeuralNetwork.java
-             └── training/               # Logic for training and monitoring.
-                 ├── ConsoleLogger.java  # (Observer Pattern)
-                 ├── Trainer.java        # The core training engine with multithreading.
-                 └── TrainingObserver.java 

## Code Flow and How It Works:
  The execution flow is orchestrated by the Main.java file and follows these logical steps:
  
  - ### Experiment Setup (Main.java):
    - The main method defines the experiments to be run for different mathematical functions and network architectures.
    - For each experiment, runExperiment is called.
  
  - ### Data Generation & Normalization:
     - generateData creates a dataset of (x, y) pairs from the given function.
     - Crucially, it normalizes all input (x) and target (y) values to a [0, 1] range. Neural networks perform best with normalized data. It returns the normalization parameters (min/max values) for later use.
  
  - ### Network Creation (Factory Pattern):
    - createNetwork is called with a specific architecture (e.g., [1, 16, 8, 1] for 1 input, 2 hidden layers, 1 output).
    - It uses the LayerFactory to construct each Layer. The factory is responsible for creating Neuron objects with the correct number of input weights.
  
  - ### Activation Functions (Strategy Pattern):
    - When LayerFactory creates neurons, it injects an ActivationFunction object (like ReLU or Sigmoid) into each one.
    - This makes the neuron's activation logic completely swappable, demonstrating the Strategy Pattern.
  
  - ### Multithreaded Training (Trainer.java):
   - A Trainer object is created, which initializes a ThreadPool with a number of threads equal to the available CPU cores.
   - A ConsoleLogger (Observer) is registered with the Trainer (Subject) to receive progress updates.
   - The trainer.train() method begins the main training loop, which iterates through epochs.
   - #### Inside each epoch:
      - The dataset is shuffled.
      - The data is divided into mini-batches (e.g., 32 samples per batch).
      - For each mini-batch, processBatch is called. This is the core of the parallel processing:
        - a. A Callable task is created for each sample in the batch. Each task is responsible for the feedforward, backpropagation, and gradient calculation for its one sample.
        - b. executor.invokeAll(tasks) submits all these tasks to the thread pool, and they are executed in parallel.
        - c. Once all threads complete, the main thread aggregates (sums up) the gradient results from all tasks.
        - d. Finally, updateWeightsAndBiases is called once to update the network's parameters using the averaged gradients from the entire batch.
      
  - ### Testing and De-Normalization:
    - After training is complete, testAndReportAccuracy evaluates the network's performance.
    - It takes a few sample normalized inputs (e.g., 0.0, 0.25, 0.5...).
    - It feeds them to the trained network.predict() method.
    - The network returns a normalized prediction (a value between 0 and 1).
    - This prediction is then de-normalized back to the original scale of the function using the min/max values saved during data generation.
    - The final de-normalized prediction is compared against the actual function's output to show the accuracy.
  
  - ### Shutdown:
    - trainer.shutdown() is called to safely terminate the thread pool. This is a crucial step to ensure the application exits cleanly.
