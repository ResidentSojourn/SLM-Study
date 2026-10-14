Creator:    Cooper Lawrence
Professor:  Dr. Glyn Gowing
Course:     COSC 4963: Applied AI
Assignment: BPE Tokenizer

Hello!

All of the code is stored in the BPE.cpp file; it just needs to compiled and ran. I included the commands I have been using to compile and run the program below. The parameters for the running the exe are the vocab size for how many tokens and then all of the following parameters are the corpuses to be used. Keep in mind the program gets substantially longer in execution time the more corpus text there is.

Currently the file outputs some information as it is running, along with a number of text files. First, it will output a tokenized version of the corpuses used; keep in mind these are not human readable. Neither is the "Tokens.txt" file it outputs, storing all of the tokens it used. The only readable output is the "Merges.txt"; this also so happens to be the one that cannot be inputted into the program. There are built-in methods for detokenizing a corpus and reading in tokens - they are both tested using the bit of commented out code near the top of main().

g++ -g BPE.cpp -o BPE.exe
./BPE.exe 1000 genesis.txt
