/*
Creator         Cooper Lawrence
Professor       Dr. Glyn Gowing
Class           COSC4936: Applied AI
Assignment      Backpropagation Neural Net
*/

#include <format>
#include <iostream>
#include <vector>
#include <cmath>
#include <random>

using namespace std;

inline static mt19937 gen{random_device{}()};
int randomInt(int max) {
    uniform_real_distribution<> dist(0, max);

    return dist(gen);
}

struct NeuralNetwork {
    int hidden_layers = 1; // Must be at least 1
    vector<int> layer_sizes; // Amount of neurons in each layer (including input and output)

    vector<vector<vector<float>>> weights; // Layer, Neuron, Input
    const float INIT_WEIGHT = 0.5f; // The weights will be set to random number +/- this value

    NeuralNetwork(int hl, vector<int> sizes)
            : hidden_layers(hl), layer_sizes(sizes) {
        
        // Set input values
        hidden_layers = hl;
        layer_sizes = sizes;
        
        weights.resize(hidden_layers + 2);
        for (int l = 1; l < hidden_layers + 2; l++) { // For each layer
            weights[l].resize(layer_sizes[l]);

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron
                weights[l][n].resize(layer_sizes[l - 1]);
            }
        }

        // Set randomized weights
        // cout << "Initializing Weights\n";
        for (int l = 1; l < hidden_layers + 2; l++) { // For each layer
            // cout << format("\tLayer {}\n", l);

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron
                // cout << format("\t\tNeuron {}\n", n);

                if (l == 0) { // If input layer
                    weights[l][n][0] = randomFloat(-INIT_WEIGHT, INIT_WEIGHT); // Only one weight (per input)
                    
                    // cout << format("\t\t\tWeight {} = {}\n", 0, weights[l][n][0]);
                } else { // If in any other layer
                    for (int i = 0; i < layer_sizes[l - 1]; i++) { // For each neuron in previous layer
                        weights[l][n][i] = randomFloat(-INIT_WEIGHT, INIT_WEIGHT);
                        
                        // cout << format("\t\t\tWeight {} = {}\n", i, weights[l][n][i]);
                    }
                }
            }
        }
    }

    // Boiler-plate code for random float with decent distribution
    inline static mt19937 gen{random_device{}()};
    float randomFloat(float min, float max) const {
        uniform_real_distribution<float> dist(min, max);

        return dist(gen);
    }

    float train(vector<float> inputs, vector<float> target_outputs, float learning_rate) {
        vector<vector<float>> weighted_sums; // Layer, Neuron - every neuron in hidden and output layers
        vector<vector<float>> activated; // Layer, Neuron - every neuron in hidden layers
        
        vector<vector<float>> outputs; // Layer, Neuron - used for iteration across all layers (even ones without activations)

        vector<vector<vector<float>>> dc_dw; // Partial of cost function with respect to weight - every weight in neuron in hidden and output layers
        vector<vector<float>> dc_da; // Partial of loss function with respect to activation - every neuron in hidden and output layers

        weighted_sums.resize(hidden_layers + 2);
        activated.resize(hidden_layers + 2);
        outputs.resize(hidden_layers + 2);
        dc_dw.resize(hidden_layers + 2);
        dc_da.resize(hidden_layers + 2);
        
        outputs[0].resize(layer_sizes[0]); // Outputs is the only one requiring input layer

        for (int l = 1; l < hidden_layers + 2; l++) { // For each layer
            weighted_sums[l].resize(layer_sizes[l]);
            activated[l].resize(layer_sizes[l]);
            outputs[l].resize(layer_sizes[l]);
            dc_dw[l].resize(layer_sizes[l]);
            dc_da[l].resize(layer_sizes[l]);

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron
                dc_dw[l][n].resize(layer_sizes[l - 1]);
            }
        }

        // --- FORWARD PASS ---

        // Input Layer
        for (int n = 0; n < layer_sizes[0]; n++) { // For each input
            outputs[0][n] = inputs[n];
        }

        // Hidden Layers
        for (int l = 1; l < hidden_layers + 2; l++) { // For each hidden layer

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron in this layer
                weighted_sums[l][n] = 0;

                // Multiply the inputs by the weights and sum them
                for (int i = 0; i < layer_sizes[l - 1]; i++) { // For each of the inputs (last layer's outputs)
                    weighted_sums[l][n] += outputs[l - 1][i] * weights[l][n][i];
                }
                
                // Activate weighted sum using sigmoid
                activated[l][n] = 1.0 / (1 + exp(-weighted_sums[l][n]));
                outputs[l][n] = activated[l][n];
            }
        }

        // Output Layer
        for (int n = 0; n < layer_sizes[hidden_layers + 1]; n++) { // For each neuron in output layer
            weighted_sums[hidden_layers + 1][n] = 0;

            // Multiply the inputs by the weights and sum them
            for (int i = 0; i < layer_sizes[hidden_layers]; i++) { // For each of the inputs (last layer's outputs)
                weighted_sums[hidden_layers + 1][n] += outputs[hidden_layers][i] * weights[hidden_layers + 1][n][i];
            }

            // Activate weighted sum using sigmoid
            activated[hidden_layers + 1][n] = 1.0 / (1 + exp(-weighted_sums[hidden_layers + 1][n]));
            outputs[hidden_layers + 1][n] = activated[hidden_layers + 1][n];
        }
        
        // --- CALCULATE COST/LOSS ---

        float cost = 0;

        for (int o = 0; o < layer_sizes[hidden_layers + 1]; o++) { // For each output
            // Add to cost the square of the difference between target and actual
            cost += (target_outputs[o] - outputs[hidden_layers + 1][o]) * (target_outputs[o] - outputs[hidden_layers + 1][o]);
        }
        
        cost /= layer_sizes[hidden_layers + 1]; // Divide by total outputs to get average

        // --- BACKWARD PASS ---

        // dc/dw = dc/da * da/dz * dz/dw
        //
        //  da/dz = a<L> * (1 - a<L>)
        //  dz/dw = a<L-1>
        //
        //  For output layer, dc/da = 2 * (actual - target)
        //  For hidden layer, dc/da = sum of next layers' (dc/da *  da/dz * dz/da<this layer>)
        //      dc/da = already computed in next layer
        //      da/dz = a<L> * (1 - a<L>)
        //      dz/da<L-1> = w <weight connecting activation / output of this to next layer>

        // Output Layer
        for (int n = 0; n < layer_sizes[hidden_layers + 1]; n++) {
            dc_da[hidden_layers + 1][n] = 2 * (target_outputs[n] - outputs[hidden_layers + 1][n]);
            
            // Get the partial derivative of cost with respect to each weight
            for (int w = 0; w < layer_sizes[hidden_layers]; w++) { // For each neuron in last layer
                dc_dw[hidden_layers + 1][n][w]
                        = dc_da[hidden_layers + 1][n] // dc/da
                        * activated[hidden_layers + 1][n] * (1 - activated[hidden_layers + 1][n]) // da/dz
                        * activated[hidden_layers][w]; // dz/dw
            }
        }

        // Hidden Layers
        for (int l = hidden_layers; l > 1; l--) { // For each hidden layer
            for (int n = 0; n < layer_sizes[l]; n++) {
                dc_da[l][n] = 0;

                // Sum the effects of this neuron on next layer
                for (int o = 0; o < layer_sizes[l + 1]; o++) {
                    dc_da[l][n]
                            += dc_da[l + 1][o] // dc/da<next>
                            * (activated[l + 1][o] * (1 - activated[l + 1][o])) // da<next>/dz<next>
                            * weights[l + 1][o][n]; // dz<next>/dw<current>
                }

                // Get the partial derivative of cost with respect to each weight
                for (int w = 0; w < layer_sizes[l - 1]; w++) { // For each neuron in last layer
                    dc_dw[l][n][w]
                        = dc_da[l][n] // dc/da
                        * activated[l][n] * (1 - activated[l][n]) // da/dz
                        * activated[l][w]; // dz/dw
                }
            }
        }

        // Input Layer
        for (int n = 0; n < layer_sizes[0]; n++) {
            dc_da[1][n] = 0;

            // Sum the effects of this neuron on next layer
            for (int o = 0; o < layer_sizes[2]; o++) {
                dc_da[1][n]
                        += dc_da[2][o] // dc/da<next>
                        * (activated[2][o] * (1 - activated[2][o])) // da<next>/dz<next>
                        * weights[2][o][n]; // dz<next>/dw<current>
            }

            // Get the partial derivative of cost with respect to each weight (of a raw input)
            for (int w = 0; w < layer_sizes[0]; w++) { // For each neuron in last layer
                dc_dw[1][n][w]
                        = dc_da[1][n] // dc/da
                        * activated[1][n] * (1 - activated[1][n]) // da/dz
                        * inputs[w]; // dz/dw
            }
        }

        // --- ADJUST WEIGHTS ---

        // cout << "Adjust Weights\n";

        for (int l = 1; l < hidden_layers + 2; l++) { // For each hidden layer and the output layer
            // cout << format("\tLayer {}\n", l);

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron in layer
                // cout << format("\t\tNeuron {}\n", n);

                for (int i = 0; i < layer_sizes[l - 1]; i++) { // For each input coming into neuron
                    weights[l][n][i] += dc_dw[l][n][i] * learning_rate;

                    // cout << format("\t\t\tWeight {} = {}\n", i, weights[l][n][i]);
                }
            }
        }

        return cost;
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
        for (int l = 1; l < hidden_layers + 2; l++) { // For each hidden layer

            for (int n = 0; n < layer_sizes[l]; n++) { // For each neuron in this layer
                float weighted_sum = 0;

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
            float weighted_sum = 0;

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

int main(int argc, char *argv[]) {
    // --- CONSTANTS ---

    const int HIDDEN_LAYERS = 1;
    const vector<int> LAYER_SIZES = {3, 3, 1};
    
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

    const int EPOCHS = 200000;
    const float LEARNING_RATE = 0.05;

    const int PRINT_EPOCHS = 50000;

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

    cout << "Training Neural Net...\n";

    float avg_cost = 0.0;
    for (int e = 0; e < EPOCHS; e++) { // For each epoch
        int data_set = randomInt(TRAINING_DATA_SIZE);
        
        avg_cost += nn.train(TRAINING_INPUTS[data_set], TRAINING_OUTPUTS[data_set], LEARNING_RATE);
        
        if ((e + 1) % PRINT_EPOCHS == 0) {
            cout << format("\tAverage cost from epochs {} - {} was {:.4f}\n",
                (e + 1) - PRINT_EPOCHS, (e + 1), (avg_cost / PRINT_EPOCHS));
            avg_cost = 0;
        }
    }

    // --- CALCULATE USER INPUT ---
    
    vector<float> results = nn.forward_pass(input_bits);
    
    int rounded_result = round(results[0]);
    float certainty = 0;
    if (rounded_result == 0)
        certainty = 1 - results[0];
    else
        certainty = results[0];
    
    cout << format("Neural Network is {:.2f}% sure the answer is {}.\n", certainty * 100, rounded_result);

    // --- BYE BYE ---

    return 0;
}