package ifndef.nn.training;

public class ConsoleLogger implements TrainingObserver {
    private final int logFrequency; // We dont want it to change after object creation
    
    public ConsoleLogger(int logFrequency) {
        this.logFrequency = logFrequency;
    }

    @Override
    public void update(int epoch, double error) {
        if (epoch % logFrequency == 0 || epoch == 1) {
            System.out.printf("Epoch: %d, MSE: %.8f%n", epoch, error);
        }
    }
}
