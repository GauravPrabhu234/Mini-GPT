import torch
import torch.nn  as nn
import torch.nn.functional as F
import random
from transformers_blocks import Block

# print("Torch version:", torch.__version__)
# print("CUDA available:", torch.cuda.is_available())
# print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

corpus = [
    "hello friends how are you",
    "the tea is very hot",
    "my name is Gaurav",
    "the roads of Delhi are busy",
    "it is raining in Mumbai",
    "the train is late again",
    "i love eating samosas and drinking tea",
    "holi is my favorite festival",
    "diwali brings lights and sweets",
    "india won the cricket match"
]

corpus = [s + " <END>" for s in corpus]
text = " ".join(corpus)
# print(text)

words = list(set(text.split()))
# print(words)

vocab_size = len(words)
print(vocab_size)

word2idx = {w: i for i,w in enumerate(words)}
# print(word2idx)

# GPT USES BPE (byte pair encoding : converts the token into numbers as tokens and predicts next words)
data = torch.tensor([word2idx[w] for w in text.split()],dtype=torch.long)
print(data)
print(len(data))

block_size = 6 # context length
embedding_dim = 32
n_heads = 2
n_layers = 2
lr = 1e-3 
epochs = 1500  

