/*
Creator:    Cooper Lawrence
Professor:  Dr. Glyn Gowing
Course:     COSC 4963: Applied AI
Assignment: BPE Tokenizer
*/

/* Improvements
Create flags list instead of having two hard-coded flags
Do not put flags in token_ids or token_strings to prevent any possible collisions (new token called "\eow")
Change all occurences of token_strings (unordered_map<int, string>) to vector<string>
Make conversion method between token_ids and token_strings
*/

#include <iostream>
#include <unordered_map>
#include <fstream>
#include <vector>
#include <utility>
#include <cstdint>
#include <string>

using namespace std;

// Tokenizes corpus only using one-character tokens with eows and eos tokens
vector<int> tokenize_corpus(string filename, unordered_map<string, int> token_ids) {
    ifstream corpus (filename); // Open corpus
    
    if (corpus.is_open()) {
        vector<int> tokenized_corpus = {};
        char this_char;
        int this_token = 0;
        
        while (corpus.get(this_char)) {
            if (this_char == ' ')
                tokenized_corpus.push_back(token_ids["\\eow"]);
            
            int token_id = token_ids[string(1, this_char)]; // Retrieve token ID
            
            tokenized_corpus.push_back(token_id); // Add to tokenized corpus

            if (this_char == '.' || this_char == '?' || this_char == '!')
                tokenized_corpus.push_back(token_ids["\\eos"]);
        }

        cout << "\tFinished tokenizing '" + filename + "'\n";

        return tokenized_corpus;
    } else {
        cout << "\tCould not find corpus '" + filename + "'\n";

        return {0};
    }
}

string removeSubstrings(string s, const string substring) {
    size_t position; // Next position of substring

    while ((position = s.find(substring)) != string::npos) // While there is still a next substring
        s.erase(position, substring.size());
    
    return s;
}

string detokenize_corpus(string filename, unordered_map<int, string> token_strings, bool showFlags) {
    ifstream input_file (filename, ios::binary | ios::ate);
    
    size_t count = input_file.tellg() / sizeof(int);
    
    vector<int> data(count);
    string detokenized_corpus;

    input_file.seekg(0);
    
    input_file.read(reinterpret_cast<char*>(data.data()), count * sizeof(int));

    for (int token : data) {
        string token_string = token_strings[token];

        if (!showFlags) {
            token_string = removeSubstrings(token_string, "\\eow");
            token_string = removeSubstrings(token_string, "\\eos");
        }

        detokenized_corpus += token_string;
    }

    cout << "\tFinished detokenizing '" + filename + "'\n";
    
    return detokenized_corpus;
}

void write_tokens(string filename, unordered_map<int, string> token_strings) {
    ofstream output_file (filename, ios::binary);

    for (int token = 0; token < token_strings.size(); token++) {
        string s = token_strings[token];

        uint32_t len = static_cast<uint32_t>(s.size());
        output_file.write(reinterpret_cast<const char*>(&len), sizeof(len));
        output_file.write(s.data(), len);
    }
}

void write_tokenized_corpus(string filename, vector<int> corpus) {
    ofstream f(filename, ios::binary | ios::trunc);
    f.write(reinterpret_cast<const char*> (corpus.data()), corpus.size() * sizeof(int));
}

unordered_map<int, string> read_tokens(string filename) {
    unordered_map<int, string> token_strings = {};
    
    ifstream input_file (filename, ios::binary);

    int token_num = 0;
    uint32_t len;

    while (input_file.read(reinterpret_cast<char*>(&len), sizeof(len))) {
        string s(len, '\0');

        input_file.read(&s[0], len);
        
        token_strings[token_num++] = move(s);
    }

    return token_strings;
}

unordered_map<string, int> build_token_ids(unordered_map<int, string> token_strings) {
    unordered_map<string, int> token_ids = {};

    for (int token = 0; token < token_strings.size(); token++) {
        token_ids[token_strings[token]] = token;
    }

    return token_ids;
}

unordered_map<int, string> build_tokens(unordered_map<int, string> token_strings, int vocab_size, vector<int> tokenized_corpuses[], int corpus_count) {
    int next_token = token_strings.size();

    ofstream merges ("Merges.txt");

    while (next_token + 1 <= vocab_size) { // While the vocab size is not hit
        unordered_map<string, int> token_frequencies = {}; // Really it is just two ints, not a string
        
        for (int corpus_num = 0; corpus_num < corpus_count; corpus_num++) { // Open corpus
            for (int token_number = 0; token_number + 1 < tokenized_corpuses[corpus_num].size(); token_number++) {
                // Add new candidate token
                string candidate_token = to_string(tokenized_corpuses[corpus_num][token_number]) + " " + to_string(tokenized_corpuses[corpus_num][token_number + 1]);

                // Increase frequency
                if (token_frequencies.count(candidate_token) > 0)
                    token_frequencies[candidate_token] = token_frequencies[candidate_token] + 1;
                else
                    token_frequencies[candidate_token] = 1;
            }
        }
        
        // Sort by frequencies
        string highest_pair;
        int highest_freq = -1;
        
        for (auto& p : token_frequencies) {
            if (p.second > highest_freq) {
                highest_pair = p.first;
                highest_freq = p.second;
            }
        }
        
        int spacePosition = highest_pair.find(' ');
        int first_token = stoi(highest_pair.substr(0, spacePosition)),
            second_token = stoi(highest_pair.substr(spacePosition + 1));
            
        if (highest_freq < 2) {
            cout << "Tokenization cannot find any frequent tokens to merge";
            
            break;
        }

        // Make most frequent candidate its own token
        token_strings[next_token] = token_strings[first_token] + token_strings[second_token];

        merges << "Merge #" + to_string(next_token - 257) + " "
                + to_string(first_token) + " ('" + token_strings[first_token] + "') + "
                + to_string(second_token) + " ('" + token_strings[second_token] + "') = "
                + to_string(next_token) + " ('" + token_strings[next_token] + "')\n\n";

        // Replace in tokenized_corpuses
        // int replaced = 0;
        for (int corpus_num = 0; corpus_num < corpus_count; corpus_num++) { // Open corpus
            for (int token_number = 0; token_number + 1 < tokenized_corpuses[corpus_num].size(); token_number++) {
                // cout << "Checking token " + to_string(tokenized_corpus[token_number]) + " at index " + to_string(token_number) + "\n";

                if (tokenized_corpuses[corpus_num][token_number] == first_token && tokenized_corpuses[corpus_num][token_number + 1] == second_token) {
                    // cout << "Found a match of (" + to_string(first_token) + " " + to_string(second_token) + ") to be replaced by " + to_string(next_token) + " at " + to_string(token_number) + "\n";
                    // cout << "\tReplaced [" + to_string(tokenized_corpus[token_number - 1]) + " " + to_string(tokenized_corpus[token_number]) + " " + to_string(tokenized_corpus[token_number + 1]) + " " + to_string(tokenized_corpus[token_number + 2]) + "]";
                    
                    tokenized_corpuses[corpus_num][token_number] = next_token;
                    tokenized_corpuses[corpus_num].erase(tokenized_corpuses[corpus_num].begin() + token_number + 1);

                    // cout << " with [" + to_string(tokenized_corpus[token_number - 1]) + " " + to_string(tokenized_corpus[token_number]) + " " + to_string(tokenized_corpus[token_number + 1]) + "] for " + to_string(next_token) + " at " + to_string(token_number) + "\n";

                    // replaced++;
                }
            }
        }

        // cout << "\tReplaced " + to_string(replaced) + " tokens with new token '" + token_strings[first_token] + token_strings[second_token] + "' (" + to_string(first_token) + " " + to_string(second_token) + ") in corpuses.\n";

        next_token++;
    }

    return token_strings;
}

int main(int argc, char* argv[]) {
    // Inputs
    if (argc < 3) {
        cerr << "Parameters: " << argv[0] << " <vocab_size> <corpus1> <corpus2> ..." << endl;
        return 1;
    }

    const int vocab_size = stoi(argv[1]);
    vector<string> corpus_names(argv + 2, argv + argc); // Collects arguments into a string vector
    
    /*
    // Token loading and detokenizer testing
    const bool showFlags = false;

    unordered_map<int, string> tokens_in = read_tokens("Tokens.txt");
    for (int token = 0; token < tokens_in.size(); token++) {
        cout << to_string(token) + " = " + tokens_in[token] + "\n";
    }
    
    for (string corpus_name : corpus_names) {
        ofstream f("Tokenized and Detokenized " + corpus_name);
        f << detokenize_corpus(corpus_name, tokens_in, showFlags);
    }
    return 0;
    */

    // Setup token IDs for UTF-8 characters
    cout << "Setting up UTF-8 characters and flags as tokens\n";
    
    unordered_map<string, int> token_ids = {};
    unordered_map<int, string> token_strings = {};
    int next_token = 0;
    
    for (int char_code = 0; char_code < 256; char_code++) { // For all 0-255 values
        unsigned char new_char = ((unsigned char) char_code); // Convert byte to char
        
        token_ids[string(1, new_char)] = next_token; // Put char in token_ids
        token_strings[next_token] = new_char; // Put id in token_strings
        
        next_token++;
    }
    
    // Set up flag tokens
    int eow_token = next_token;
    token_ids["\\eow"] = next_token;
    token_strings[next_token] = "\\eow";
    next_token++;

    int eos_token = next_token;
    token_ids["\\eos"] = next_token;
    token_strings[next_token] = "\\eos";
    next_token++;
    
    cout << "\tFinished initial tokens (" + to_string(next_token) + " total)\n";

    // Open and tokenize corpus streams
    cout << "Tokenizing corpuses\n";
    
    vector<int> tokenized_corpuses[corpus_names.size()] = {{}};

    int initial_corpus_sizes[corpus_names.size()];

    for (int corpus_num = 0; corpus_num < corpus_names.size(); corpus_num++) {
        tokenized_corpuses[corpus_num] = (tokenize_corpus(corpus_names[corpus_num], token_ids));
        initial_corpus_sizes[corpus_num] = tokenized_corpuses[corpus_num].size();
    }

    // Build tokens using tokenized corpuses
    cout << "Building tokens\n";

    token_strings = build_tokens(token_strings, vocab_size, tokenized_corpuses, corpus_names.size());
    
    for (int corpus_num = 0; corpus_num < corpus_names.size(); corpus_num++) {
        cout << "\t'" + corpus_names[corpus_num] + "' went from "
                + to_string(initial_corpus_sizes[corpus_num]) + " tokens to "
                + to_string(tokenized_corpuses[corpus_num].size()) + " tokens ("
                + to_string((int) ((1 -
                    ((double) tokenized_corpuses[corpus_num].size() / initial_corpus_sizes[corpus_num])
                    ) * 100))
                + "% reduction)\n";
    }

    // Write all tokens
    cout << "Writing results to files\n";

    write_tokens("Tokens.txt", token_strings);

    for (int corpus_num = 0; corpus_num < corpus_names.size(); corpus_num++)
        write_tokenized_corpus(("Tokenized " + corpus_names[corpus_num]), tokenized_corpuses[corpus_num]);

    cout << "BPE Tokenizer completed\n";

    return 0;
}