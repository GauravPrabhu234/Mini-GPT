import torch
import torch.nn  as nn
import torch.nn.functional as F
import random
from transformers_blocks import Block

# print("Torch version:", torch.__version__)
# print("CUDA available:", torch.cuda.is_available())
# print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

# corpus = [
#     "hello friends how are you",
#     "the tea is very hot",
#     "my name is Gaurav",
#     "the roads of Delhi are busy",
#     "it is raining in Mumbai",
#     "the train is late again",
#     "i love eating samosas and drinking tea",
#     "holi is my favorite festival",
#     "diwali brings lights and sweets",
#     "india won the cricket match"
# ]

# corpus = [s + " <END>" for s in corpus]
# text = " ".join(corpus)
# # print(text)

# words = list(set(text.split()))
# # print(words)

# vocab_size = len(words)
# print(vocab_size)

# word2idx = {w: i for i,w in enumerate(words)}
# # print(word2idx)

# idx2word = {i: w for w, i in word2idx.items()} 
# print("idx2word : ", idx2word) 

# # GPT USES BPE (byte pair encoding : converts the token into numbers as tokens and predicts next words)
# data = torch.tensor([word2idx[w] for w in text.split()],dtype=torch.long)
# print(data)
# print(len(data))

'''
data = tensor([14,  6,  8, 41, 31, 30, 20,  2,  7, 18, 39, 30, 12, 36,  7, 40, 30, 20,
         0,  9, 16, 41, 15, 30, 34,  7, 35, 25, 37, 30, 20, 21,  7, 13, 10, 30,
        27, 29, 38, 19,  5, 32,  2, 30, 22,  7, 12, 26,  3, 30,  1, 24, 11,  5,
        17, 30,  4, 33, 20, 28, 23, 30])

hello = 6 - [32 values]
friends = 12 -32 dimensional vector [0.45.,0.76,0.004......]
'''

block_size = 6 # context length
embedding_dim = 32
n_heads = 2
n_layers = 2
lr = 1e-3 
epochs = 1500  

def get_batch(batch_size = 16):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x,y

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size , embedding_dim)

        self.position_embedding = nn.Embedding(block_size,embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim , block_size , n_heads) for _ in range(n_layers)])

        self.ln_f =nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim , vocab_size)

    def forward(self , idx , targets=None):
        B , T = idx.shape
        tok_emb = self.token_embedding(idx)

        pos_emb = self.position_embedding(torch.arange(T,device = idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T , C), targets.view(B*T))
        return logits,  loss

    def generate(self , idx , max_new_tokens):
        for _ in range(max_new_tokens): # HELLO- 1st iteration , in second iteration hello friends will become the input
            idx_cond = idx[:,-block_size :]
            logits, _= self(idx_cond)
            logits = logits[:, -1 , :] # raw output of model
            probs = F.softmax(logits , dim=1) # 0-1
            next_idx = torch.multinomial(probs , 1) # friends as friends have max prob to become next word
            idx = torch.cat((idx,next_idx),dim=1) # hello friends
        return idx   

model = TinyGPT()

optimizer = torch.optim.AdamW(model.parameters() , lr=lr)
for step in range(epochs):
    xb , yb = get_batch()
    logits , loss = model(xb,yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        print(f"Step {step} , loss = {loss.item():.4f}")

context = torch.tensor([[word2idx["hello"]]], dtype=torch.long)
out = model.generate(context , max_new_tokens=15)

print(" ".join(idx2word[int(i)] for i in out[0]))
