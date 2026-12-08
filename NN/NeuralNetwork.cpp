// Cooper Lawrence

#include <iostream>
#include <vector>
#include <cmath>
#include <random>

using namespace std;

inline static mt19937 gen{random_device{}()};

static bool testing = false;

int randomInt(int max) {
    uniform_int_distribution<int> dist(0, max - 1);

    return dist(gen);
}

float randomFloat(float min, float max) {
    uniform_real_distribution<float> dist(min, max);

    return dist(gen);
}

struct NeuralNetwork {
    // Parameters
    int hidden_layers = 1; // Must be at least 1
    vector<int> layer_sizes; // Amount of neurons in each layer (including input and output)

    float weight_rnd = 0.5f; // The weights will be set to random number +/- this value

    // Internal Variables
    vector<vector<vector<float>>> weights; // Layer, Neuron, Input. Layer 0 is never used, since it is the input layer
    vector<vector<float>> biases; // Layer, Neuron. Layer 0 is never used, since it is the input layer

    NeuralNetwork(int hl, vector<int> sizes)
            : hidden_layers(hl), layer_sizes(sizes) {
        
        // Resize matrices
        weights.resize(hidden_layers + 2);
        biases.resize(hidden_layers + 2);
        for (int l = 1; l < hidden_layers + 2; l++) { // For each layer
            weights[l].resize(layer_sizes[l]);
            biases[l].resize(layer_sizes[l]);

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron
                weights[l][n].resize(layer_sizes[l - 1]);
            }
        }

        // Set randomized weights
        if (testing) cout << "Initializing Weights and Biases\n";
        for (int l = 1; l < hidden_layers + 2; l++) { // For each layer
            if (testing) cout << "\tLayer " + to_string(l) + "\n";

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron
                if (testing) cout << "\t\tNeuron " + to_string(n) + "\n";
                biases[l][n] = randomFloat(-weight_rnd, weight_rnd);

                for (int w = 0; w < layer_sizes[l - 1]; w++) { // For each neuron in previous layer
                    weights[l][n][w] = randomFloat(-weight_rnd, weight_rnd);
                    
                    if (testing) cout << "\t\t\tWeight " + to_string(w) + " = " + to_string(weights[l][n][w]) + "\n";
                }
            }
        }
    }

    vector<float> forward_pass(vector<float> inputs) const {
        vector<vector<float>> outputs; // Layer, Neuron - used for iteration across all layers (even ones without activations)
        
        outputs.resize(hidden_layers + 2);
        
        for (int l = 0; l < hidden_layers + 2; l++) { // For each layer
            outputs[l].resize(layer_sizes[l]);
        }

        // Input Layer
        for (int n = 0; n < layer_sizes[0]; n++) { // For each input
            outputs[0][n] = inputs[n];
        }
        
        // Hidden Layers
        for (int l = 1; l < hidden_layers + 1; l++) { // For each hidden layer

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron in this layer
                float weighted_sum = biases[l][n];

                // Multiply the inputs by the weights and sum them
                for (int i = 0; i < layer_sizes[l - 1]; i++) { // For each of the inputs (last layer's outputs)
                    weighted_sum += outputs[l - 1][i] * weights[l][n][i];
                }
                
                // Activate weighted sum using sigmoid
                outputs[l][n] = 1.0 / (1 + exp(-weighted_sum));
            }
        }
        
        // Output Layer
        for (int n = 0; n < layer_sizes[hidden_layers + 1]; n++) { // For each neuron in output layer
            float weighted_sum = biases[hidden_layers + 1][n];

            // Multiply the inputs by the weights and sum them
            for (int i = 0; i < layer_sizes[hidden_layers]; i++) { // For each of the inputs (last layer's outputs)
                weighted_sum += outputs[hidden_layers][i] * weights[hidden_layers + 1][n][i];
            }

            // Activate weighted sum using sigmoid
            outputs[hidden_layers + 1][n] = 1.0 / (1 + exp(-weighted_sum));
        }
        
        return outputs[hidden_layers + 1];
    }
    
};

struct Trainer {
    NeuralNetwork& nn;

    vector<vector<float>> weighted_sums; // Layer, Neuron - every neuron in hidden and output layers
    vector<vector<float>> activated; // Layer, Neuron - every neuron in hidden layers
        
    vector<vector<float>> outputs; // Layer, Neuron - used for iteration across all layers (even ones without activations)

    vector<vector<vector<float>>> dc_dw; // Partial of cost function with respect to weight - every weight in neuron in hidden and output layers
    vector<vector<float>> dc_da; // Partial of cost function with respect to activation - every neuron in hidden and output layers

    vector<vector<float>> dc_db; // Partial of cost function with respect to bias - every neuron in hidden and output layers

    enum CostFunction { MSE, CROSS_ENTROPY }; // Mean Square Error, Binary Cross-Entropy
    CostFunction cost_function;

    float cost;

    vector<float> inputs;
    vector<float> target_outputs;

    Trainer(NeuralNetwork& neural_network, vector<float> in, vector<float> target_out, CostFunction cost_function = MSE)
            : nn(neural_network), inputs(in), target_outputs(target_out), cost_function(cost_function) {
        weighted_sums.resize(nn.hidden_layers + 2);
        activated.resize(nn.hidden_layers + 2);
        outputs.resize(nn.hidden_layers + 2);
        dc_dw.resize(nn.hidden_layers + 2);
        dc_da.resize(nn.hidden_layers + 2);
        dc_db.resize(nn.hidden_layers + 2);

        outputs[0].resize(nn.layer_sizes[0]); // Outputs is the only one requiring input layer

        for (int l = 1; l < nn.hidden_layers + 2; l++) { // For each layer
            weighted_sums[l].resize(nn.layer_sizes[l]);
            activated[l].resize(nn.layer_sizes[l]);
            outputs[l].resize(nn.layer_sizes[l]);
            dc_dw[l].resize(nn.layer_sizes[l]);
            dc_da[l].resize(nn.layer_sizes[l]);
            dc_db[l].resize(nn.layer_sizes[l]);

            for (int n = 0; n < nn.layer_sizes[l]; n++) { // For each neuron
                dc_dw[l][n].resize(nn.layer_sizes[l - 1]);
            }
        }
    }

    void forwardPass() {
        // Input Layer
        for (int n = 0; n < nn.layer_sizes[0]; n++) { // For each input
            outputs[0][n] = inputs[n];
        }

        // Hidden Layers
        for (int l = 1; l < nn.hidden_layers + 1; l++) { // For each hidden layer

            for (int n = 0; n < nn.layer_sizes[l]; n++) { // For each neuron in this layer
                weighted_sums[l][n] = nn.biases[l][n];

                // Multiply the inputs by the weights and sum them
                for (int i = 0; i < nn.layer_sizes[l - 1]; i++) { // For each of the inputs (last layer's outputs)
                    weighted_sums[l][n] += outputs[l - 1][i] * nn.weights[l][n][i];
                }
                
                // Activate weighted sum using sigmoid
                activated[l][n] = 1.0 / (1 + exp(-weighted_sums[l][n]));
                outputs[l][n] = activated[l][n];
            }
        }

        // Output Layer
        for (int n = 0; n < nn.layer_sizes[nn.hidden_layers + 1]; n++) { // For each neuron in output layer
            weighted_sums[nn.hidden_layers + 1][n] = nn.biases[nn.hidden_layers + 1][n];

            // Multiply the inputs by the weights and sum them
            for (int i = 0; i < nn.layer_sizes[nn.hidden_layers]; i++) { // For each of the inputs (last layer's outputs)
                weighted_sums[nn.hidden_layers + 1][n] += outputs[nn.hidden_layers][i] * nn.weights[nn.hidden_layers + 1][n][i];
            }

            // Activate weighted sum using sigmoid
            activated[nn.hidden_layers + 1][n] = 1.0 / (1 + exp(-weighted_sums[nn.hidden_layers + 1][n]));
            outputs[nn.hidden_layers + 1][n] = activated[nn.hidden_layers + 1][n];
        }
    }

    void calculateCost() {
        cost = 0;

        if (cost_function == MSE) {
            for (int o = 0; o < nn.layer_sizes[nn.hidden_layers + 1]; o++) { // For each output
                // Add to cost the square of the difference between target and actual
                float difference = target_outputs[o] - outputs[nn.hidden_layers + 1][o];
                cost += difference * difference;
            }
            
            cost /= nn.layer_sizes[nn.hidden_layers + 1]; // Divide by total outputs to get average
        } else if (cost_function == CROSS_ENTROPY) {
            for (int o = 0; o < nn.layer_sizes[nn.hidden_layers + 1]; o++) { // For each output
                float out = outputs[nn.hidden_layers + 1][o];
                
                // Clamp values to prevent log(0)
                if (out < 0.000001f)
                    out = 0.000001f;
                else if (out > 0.999999f)
                    out = 0.999999f;

                cost += target_outputs[o] * log(out)
                        + (1 - target_outputs[o]) * log((1 - out));
            }

            cost /= -nn.layer_sizes[nn.hidden_layers + 1]; // Divide by total outputs to get average
        }
        
    }

    void backwardPass() {
        // dc/dw = dc/da * da/dz * dz/dw
        //
        //  da/dz = a<L> * (1 - a<L>)
        //  dz/dw = a<L-1>
        //
        //  For output layer using MSE, dc/da = 2 * (actual - target) / N 
        //  For output layer using Cross-Entropy, dc/da = (actual - target) / output_count * actual * (1 - actual)
        //  For hidden layer, dc/da = sum of next layers' (dc/da *  da/dz * dz/da<this layer>)
        //      dc/da = already computed in next layer
        //      da/dz = a<L> * (1 - a<L>)
        //      dz/da<L-1> = w <weight connecting activation / output of this to next layer>
        //
        // dc/db = dc/da * da/dz * dz/dw
        //  
        //  dc/da = 2 * (actual - target)
        //  dz/db = 1

        // Output Layer
        for (int n = 0; n < nn.layer_sizes[nn.hidden_layers + 1]; n++) {
            if (cost_function == CROSS_ENTROPY) {
                float out = outputs[nn.hidden_layers + 1][n];

                // Clamp values to prevent division by zero
                if (out < 0.000001f)
                    out = 0.000001f;
                else if (out > 0.999999f)
                    out = 0.999999f;

                dc_da[nn.hidden_layers + 1][n] = (out - target_outputs[n])
                        / (nn.layer_sizes[nn.hidden_layers + 1] * out * (1 - out));
                // da_dz = (outputs[nn.hidden_layers + 1][n] * (1 - outputs[nn.hidden_layers + 1][n]));
                // dz_dw = a<L - 1>
                // This calculation could be simplified, but then dc_da would not be set

                // Get the partial derivative of cost with respect to each weight
                for (int w = 0; w < nn.layer_sizes[nn.hidden_layers]; w++) { // For each neuron in last layer
                    dc_dw[nn.hidden_layers + 1][n][w]
                            = dc_da[nn.hidden_layers + 1][n] // dc/da
                            * (out * (1 - out)) // da/dz
                            * activated[nn.hidden_layers][w]; // dz/dw
                }

                // Calculate the bias gradient
                dc_db[nn.hidden_layers + 1][n] =
                    dc_da[nn.hidden_layers + 1][n] // dc/da
                    * (out * (1 - out)); // da/dz
                    // dz/db = 1
            } else { // MSE
                dc_da[nn.hidden_layers + 1][n] = 2 * (outputs[nn.hidden_layers + 1][n] - target_outputs[n]) / nn.layer_sizes[nn.hidden_layers + 1];

                // Get the partial derivative of cost with respect to each weight
                for (int w = 0; w < nn.layer_sizes[nn.hidden_layers]; w++) { // For each neuron in last layer
                    dc_dw[nn.hidden_layers + 1][n][w]
                            = dc_da[nn.hidden_layers + 1][n] // dc/da
                            * activated[nn.hidden_layers + 1][n] * (1 - activated[nn.hidden_layers + 1][n]) // da/dz
                            * activated[nn.hidden_layers][w]; // dz/dw
                }

                // Calculate the bias gradient
                dc_db[nn.hidden_layers + 1][n] =
                    dc_da[nn.hidden_layers + 1][n] // dc/da
                    * activated[nn.hidden_layers + 1][n] * (1 - activated[nn.hidden_layers + 1][n]); // da/dz
                    // dz/db = 1
            }
        }

        // Hidden Layers
        for (int l = nn.hidden_layers; l > 0; l--) { // For each hidden layer
            for (int n = 0; n < nn.layer_sizes[l]; n++) {
                dc_da[l][n] = 0;

                // Sum the effects of this neuron on next layer
                for (int o = 0; o < nn.layer_sizes[l + 1]; o++) {
                    dc_da[l][n]
                            += dc_da[l + 1][o] // dc/da<next>
                            * (activated[l + 1][o] * (1 - activated[l + 1][o])) // da<next>/dz<next>
                            * nn.weights[l + 1][o][n]; // dz<next>/dw<current>
                }

                // Get the partial derivative of cost with respect to each weight
                for (int w = 0; w < nn.layer_sizes[l - 1]; w++) { // For each neuron in last layer
                    dc_dw[l][n][w]
                        = dc_da[l][n] // dc/da
                        * activated[l][n] * (1 - activated[l][n]) // da/dz
                        * outputs[l - 1][w]; // dz/dw
                }

                dc_db[l][n] =
                    dc_da[l][n] //dc/da
                    * activated[l][n] * (1 - activated[l][n]); // da/dz
                    // dz/db = 1
            }
        }

    }

    static void adjust(NeuralNetwork& nn, const vector<vector<vector<float>>> weight_changes, const vector<vector<float>> bias_changes, const float learning_rate) {
        if (testing) cout << "\t\t\tAdjusting Weights\n";

        for (int l = 1; l < nn.hidden_layers + 2; l++) { // For each hidden layer and the output layer
            if (testing) cout << "\t\t\t\tLayer " + to_string(l) + "\n";

            for (int n = 0; n < nn.layer_sizes[l]; n++) { // For each neuron in layer
                if (testing) cout << "\t\t\t\t\tNeuron " + to_string(n) + "\n";

                for (int w = 0; w < nn.layer_sizes[l - 1]; w++) { // For each input coming into neuron
                    if (testing) cout << "\t\t\t\t\t\tWeight " + to_string(w) + " from " + to_string(nn.weights[l][n][w]) + " to ";
                    
                    nn.weights[l][n][w] -= weight_changes[l][n][w] * learning_rate;

                    if (testing) cout << to_string(nn.weights[l][n][w]) + "\n";
                }

                nn.biases[l][n] -= bias_changes[l][n] * learning_rate;
            }
        }
    }

    // Batch trains the given neural network by stepping through each input/output set and averaging weight changes over all of them
    static float train(NeuralNetwork& nn,
            vector<vector<float>> inputs, vector<vector<float>> outputs,
            CostFunction cost_function,
            float learning_rate = 0.1, int sessions = 3) {
        vector<vector<vector<float>>> dc_dw_sum;
        vector<vector<float>> dc_db_sum;

        // Set up size for each session
        dc_dw_sum.resize(nn.hidden_layers + 2);
        dc_db_sum.resize(nn.hidden_layers + 2);

        for (int l = 1; l < nn.hidden_layers + 2; l++) { // For each layer
            dc_dw_sum[l].resize(nn.layer_sizes[l]);
            dc_db_sum[l].resize(nn.layer_sizes[l]);

            for (int n = 0; n < nn.layer_sizes[l]; n++) { // For each neuron
                dc_dw_sum[l][n].resize(nn.layer_sizes[l - 1]);
            }
        }

        // Sum up weight changes from training sessions
        float cost_sum = 0;

        for (int s = 0; s < sessions; s++) {
           Trainer pass(nn, inputs[s], outputs[s], cost_function);

            pass.forwardPass();
            pass.calculateCost();
            pass.backwardPass();

            for (int l = 1; l < nn.hidden_layers + 2; l++) { // For each layer after input layer
                if (testing) cout << "\t\t\t\tLayer " + to_string(l) + "\n";

                for (int n = 0; n < nn.layer_sizes[l]; n++) { // For each neuron
                    if (testing) cout << "\t\t\t\t\tNeuron " + to_string(n) + "\n";

                    // Sum weight changes
                    for (int w = 0; w < nn.layer_sizes[l - 1]; w++) {
                        if (testing) cout << "\t\t\t\t\t\tWeight " + to_string(w) + " change increased by " + to_string(pass.dc_dw[l][n][w]) + "\n";

                        dc_dw_sum[l][n][w] += pass.dc_dw[l][n][w];
                    }

                    // Sum bias changes
                    dc_db_sum[l][n] += pass.dc_db[l][n];
                }
            }

            cost_sum += pass.cost;

            if (testing) cout << "\t\tSession " + to_string(s + 1) + " yielded cost " + to_string(pass.cost) + "\n";
        }

        // Take average of changes
        for (int l = 1; l < nn.hidden_layers + 2; l++) { // For each layer
            for (int n = 0; n < nn.layer_sizes[l]; n++) { // For each neuron
                for (int w = 0; w < nn.layer_sizes[l - 1]; w++) {
                    dc_dw_sum[l][n][w] /= sessions;
                }

                 dc_db_sum[l][n] /= sessions;
            }
        }

        // Adjust weights and return
        adjust(nn, dc_dw_sum, dc_db_sum, learning_rate);

        return cost_sum / sessions;
    }

    // For each epoch, trains the given neural network with randomized input/output sets
    static float trainEpochs(NeuralNetwork& nn,
            vector<vector<float>> inputs, vector<vector<float>> outputs, int training_set_count,
            int epochs = 10, float learning_rate = 0.1, int sessions = 10, CostFunction cost_function = MSE) {
        const int INPUT_LAYER_SIZE = nn.layer_sizes[0];
        const int OUTPUT_LAYER_SIZE = nn.layer_sizes[nn.hidden_layers + 1];

        float cost_sum = 0;
        for (int e = 0; e < epochs; e++) {
            if (testing) cout << "\tEpoch " + to_string((e + 1)) + "\n";

            vector<vector<float>> epoch_inputs;
            vector<vector<float>> epoch_outputs;

            epoch_inputs.resize(sessions);
            epoch_outputs.resize(sessions);

            for (int s = 0; s < sessions; s++) {
                int dataset = randomInt(training_set_count);

                if (testing) cout << "\t\tSession " + to_string(s + 1) + " dataset chosen: " + to_string(dataset) + "\n";

                epoch_inputs[s].resize(INPUT_LAYER_SIZE);
                epoch_outputs[s].resize(OUTPUT_LAYER_SIZE);

                if (testing) cout << "\t\t\tInputs: ";
                for (int i = 0; i < INPUT_LAYER_SIZE; i++) {
                    if (testing) cout << to_string(inputs[dataset][i]) + " ";

                    epoch_inputs[s][i] = inputs[dataset][i];
                }
                if (testing) cout << "\n";

                if (testing) cout << "\t\t\tOutputs: ";
                for (int i = 0; i < OUTPUT_LAYER_SIZE; i++) {
                    if (testing) cout << to_string(outputs[dataset][i]) + " ";

                    epoch_outputs[s][i] = outputs[dataset][i];
                }
                if (testing) cout << "\n";
            }

            float cost = train(nn, epoch_inputs, epoch_outputs, cost_function, learning_rate, sessions);
            cost_sum += cost;

            if (testing) cout << "\tEpoch " + to_string(e + 1) + " yielded cost " + to_string(cost) + "\n";
        }

        return cost_sum /= epochs;
    }

};

int main(int argc, char *argv[]) {
    // --- CONSTANTS ---

    const int HIDDEN_LAYERS = 3; // Don't forget to change me!
    const vector<int> LAYER_SIZES = {3, 10, 10, 10, 1};
    
    const int EPOCHS = 1000;
    const float LEARNING_RATE = 0.01;
    const int SESSION_SIZE = 100;

    const int TRAINING_DATA_SIZE = 8;
    const vector<vector<float>> TRAINING_INPUTS = {
        {0, 0, 0},
        {0, 0, 1},
        {0, 1, 0},
        {0, 1, 1},
        {1, 0, 0},
        {1, 0, 1},
        {1, 1, 0},
        {1, 1, 1}
    };
    const vector<vector<float>> TRAINING_OUTPUTS = {
        {0},
        {1},
        {1},
        {1},
        {0},
        {1},
        {1},
        {0}
    };

    // --- PARSE INPUT ---

    if (argc < 4 || argc > 4) {
        cout << "Parameters must be: <input bit 1> <input bit 2> <input bit 3>\n";
        return 1;
    }

    vector<float> input_bits = {-1, -1, -1};
    try {
        input_bits[0] = stof(argv[1]);
        input_bits[1] = stof(argv[2]);
        input_bits[2] = stof(argv[3]);
    } catch (const invalid_argument& e) {
        cout << "Parameters must be bits (0 or 1)\n";
        return 1;
    }

    for (int b = 0; b < 3; b++) {
        if (input_bits[b] != 0 && input_bits[b] != 1) {
            cout << "Parameters must be bits (0 or 1)\n";
            return 1;
        }
    }

    // --- SETUP AND TRAIN NEURAL NETWORK ---

    NeuralNetwork nn{HIDDEN_LAYERS, LAYER_SIZES};

    cout << "Training Neural Net\n";

    float cost = Trainer::trainEpochs(nn, TRAINING_INPUTS, TRAINING_OUTPUTS, TRAINING_DATA_SIZE, EPOCHS, LEARNING_RATE, SESSION_SIZE);
    
    cout << "Average cost is " + to_string(cost) + "\n";

    // --- CALCULATE USER INPUT ---
    
    vector<float> results = nn.forward_pass(input_bits);
    
    int rounded_result = round(results[0]);
    float certainty = 0;
    if (rounded_result == 0)
        certainty = 1 - results[0];
    else
        certainty = results[0];
    
    cout << "Neural Network is " + to_string((certainty * 100)) + "\% sure the answer is " + to_string(rounded_result) + "\n";

    return 0;
}