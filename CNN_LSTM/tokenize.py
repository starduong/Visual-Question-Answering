from collections import Counter
import spacy

class CustomVocab:
    def __init__(self, data_iter, min_freq=2, specials=['<pad>', '<sos>', '<eos>', '<unk>']):
        self.itos = specials.copy()
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.unk_index = self.stoi.get('<unk>', None)
        
        counter = Counter()
        for tokens in data_iter:
            counter.update(tokens)
            
        for tok, freq in counter.items():
            if freq >= min_freq and tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)
                
    def __len__(self):
        return len(self.itos)
        
    def __getitem__(self, token):
        return self.stoi.get(token, self.unk_index)
        
    def set_default_index(self, index):
        self.unk_index = index

def get_tokens(data_iter):
    eng = spacy.load("en_core_web_sm")
    for sample in data_iter:
        question = sample["question"]
        yield [token.text for token in eng.tokenizer(question)]

def tokenize(question, max_sequence_length, vocab):
    eng = spacy.load("en_core_web_sm")
    tokens = [token.text for token in eng.tokenizer(question)]
    sequence = [vocab[token] for token in tokens]
    if len(sequence) < max_sequence_length:
        sequence += [vocab['<pad>']]*(max_sequence_length - len(sequence))
    else:
        sequence = sequence[:max_sequence_length]

    return sequence
