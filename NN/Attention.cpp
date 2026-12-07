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

struct AttentionHead {

    // Parameters
    int embedding_dimensions = 256; // The length of each vector that embeds a token
    int head_count = 1; // The amount of heads in the multi-head attention block
    int sequence_length = 10;

    // Internal Variables
    int head_size; // The size of the head, d<head> = embedding_dimensions / head_count

    vector<vector<float>> key_weights, query_weights, value_weights; // Matrices of size (embedding_dimensions x embedding_dimensions)

    const float INIT_WEIGHT = 0.5f; // The weights will be set to random number +/- this value

    AttentionHead() {
        // Set head size
        head_size = embedding_dimensions / head_count;

        // Resize Weights
        query_weights.resize(embedding_dimensions);
        key_weights.resize(embedding_dimensions);
        value_weights.resize(embedding_dimensions);

        for (int c = 0; c < embedding_dimensions; c++) {
            query_weights[c].resize(embedding_dimensions);
            key_weights[c].resize(embedding_dimensions);
            value_weights[c].resize(embedding_dimensions);
        }
    }

};

struct Trainer {
    AttentionHead att_head;

    vector<vector<float>> key, query, value; // Matrices of size (sequence_length x embedding_dimensions)
    vector<vector<float>> key_transpose; // Matrix of size (embedding_dimensions x sequence_length)
    vector<vector<float>> scores_raw; // Matrix of size (sequence_length x sequence_length)
    vector<vector<float>> attention_scores; // Matrix of size (sequence_length x sequence_length)
    vector<vector<float>> context_vectors; // Matrix of size (sequence_length x embedding_dimensions)

    vector<vector<float>> x; // x is the input matrix of size (sequence length x embedding_dimensions)

    Trainer(AttentionHead& attention_head, vector<vector<float>> input) : att_head(attention_head), x(input) {
        // Resize matrices
        key.resize(att_head.embedding_dimensions);
        query.resize(att_head.embedding_dimensions);
        value.resize(att_head.embedding_dimensions);

        key_transpose.resize(att_head.sequence_length);
        scores_raw.resize(att_head.sequence_length);
        attention_scores.resize(att_head.sequence_length);

        context_vectors.resize(att_head.embedding_dimensions);

        for (int e = 0; e < att_head.embedding_dimensions; e++) {
            key[e].resize(att_head.sequence_length);
            query[e].resize(att_head.sequence_length);
            value[e].resize(att_head.sequence_length);

            context_vectors[e].resize(att_head.sequence_length);
        }

        for (int s = 0; s < att_head.sequence_length; s++) {
            key_transpose[s].resize(att_head.embedding_dimensions);
            scores_raw[s].resize(att_head.sequence_length);
            attention_scores[s].resize(att_head.sequence_length);
        }
    }

    void forwardPass() {
        // Calculate Key, Query, and Value
        // K = X * W<K>, Q = X * W<Q>, V = X * W<V> 
        for (int c = 0; c < att_head.embedding_dimensions; c++) {
            for (int r = 0; r < att_head.sequence_length; r++) {
                float key_sum = 0, query_sum = 0, value_sum = 0;

                // Matrix multiply to get input matrix (x) times weight matrix
                for (int i = 0; i < att_head.embedding_dimensions; i++) {
                    key_sum += x[c][i] * att_head.key_weights[i][r];
                    query_sum += x[c][i] * att_head.query_weights[i][r];
                    value_sum += x[c][i] * att_head.value_weights[i][r];
                }

                key[c][r] = key_sum;
                query[c][r] = query_sum;
                value[c][r] = value_sum;

                key_transpose[r][c] = key_sum;
            }
        }

        // Calculate Raw Scores
        // S = Q * K^T / sqrt(d<k>)
        float denominator = sqrt(att_head.embedding_dimensions); // Denominator of function scales scores

        for (int c = 0; c < att_head.sequence_length; c++) {
            for (int r = 0; r < att_head.sequence_length; r++) {
                float scores_raw_sum = 0;

                // Matrix multiply to get query matrix * key matrix transposed
                for (int i = 0; i < att_head.embedding_dimensions; i++) {
                    scores_raw_sum += query[c][i] * key_transpose[i][r];
                }

                scores_raw[c][r] = scores_raw_sum / denominator;
            }
        }
        
        // Mask Attention Scores
        // Everything past the diagonal becomes 0 or -infinity

        // Calculate (Normalized) Attention Scores
        // A = softmax(S)
        for (int r = 0; r < att_head.sequence_length; r++) {
            // softmax(x<i>) = e^(x<i>) / sum<j> [ e^(x<j>) ]

            // Set exponential (numerator) and get exponential sum (denominator)
            float exponential_sum = 0;
            for (int i = 0; i < att_head.sequence_length; i++) {
                float exponential = exp(scores_raw[i][r]);
                attention_scores[i][r] = exponential;
                exponential_sum += exponential;
            }

            // Divide by exponential sum
            for (int i = 0; i < att_head.sequence_length; i++) {
                attention_scores[i][r] /= exponential_sum;
            }
        }

        // Calculate Context Vector
        // C = A * V
        for (int c = 0; c < att_head.embedding_dimensions; c++) {
            for (int r = 0; r < att_head.sequence_length; r++) {
                float context_vector_sum = 0;

                // Matrix multiply to get attention score matrix * value matrix
                for (int i = 0; i < att_head.sequence_length; i++) {
                    context_vector_sum += attention_scores[c][i] * value[i][r];
                }

                context_vectors[c][r] = context_vector_sum;
            }
        }
    }

    void calculateCost() {

    }

    void backwardPass() {
        // Calculate value weight changes
        // dc/dW<V> = dc/dV * dV/dW<V>
        // dc/dV = A^T * upstream gradient
        // dV/dW<V> = W

        // Calculate key and query weight changes
        // dc/dW<Q> = dc/dA * dA/dS * dS/dQ * dQ/dW<Q>
        // dc/dW<K> = dc/dA * dA/dS * dS/dK * dQ/dW<K>
        // dc/dA = V^T * upstream gradient
    }

};

int main(int argc, char *argv[]) {

    // Create input matrix of shape (sequence length x model dimension)

    return 0;
}
