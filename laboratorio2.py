import numpy as np
import pandas as pd

# VOCABULARIO

vocab = {
    "o":0,
    "banco":1,
    "bloqueou":2,
    "cartao":3
}

df = pd.DataFrame(list(vocab.items()), columns=["palavra","id"])

frase = ["o","banco","bloqueou","cartao"]
ids = [vocab[p] for p in frase]

# EMBEDDINGS

vocab_size = len(vocab)
d_model = 64
d_ff = 256

embedding_table = np.random.randn(vocab_size,d_model)

X = embedding_table[ids]
X = X[np.newaxis,:,:]

print("Entrada:", X.shape)

# SOFTMAX

def softmax(x):

    exp = np.exp(x - np.max(x,axis=-1,keepdims=True))
    return exp / np.sum(exp,axis=-1,keepdims=True)

# LAYER NORM

def layer_norm(x,eps=1e-6):

    mean = np.mean(x,axis=-1,keepdims=True)
    var = np.var(x,axis=-1,keepdims=True)

    return (x-mean)/np.sqrt(var+eps)

# SELF ATTENTION

def attention(X):

    batch,tokens,d_model = X.shape

    WQ = np.random.randn(d_model,d_model)
    WK = np.random.randn(d_model,d_model)
    WV = np.random.randn(d_model,d_model)

    Q = X @ WQ
    K = X @ WK
    V = X @ WV

    scores = Q @ K.transpose(0,2,1)

    scores = scores / np.sqrt(d_model)

    attn = softmax(scores)

    output = attn @ V

    return output

# FEED FORWARD

def relu(x):
    return np.maximum(0,x)

def feed_forward(x):

    W1 = np.random.randn(d_model,d_ff)
    b1 = np.zeros(d_ff)

    W2 = np.random.randn(d_ff,d_model)
    b2 = np.zeros(d_model)

    h = x @ W1 + b1
    h = relu(h)

    out = h @ W2 + b2

    return out

# BLOCO DO ENCODER

def encoder_layer(X):

    # atenção
    att = attention(X)

    # residual + norm
    X1 = layer_norm(X + att)

    # FFN
    ffn = feed_forward(X1)

    # residual + norm
    X2 = layer_norm(X1 + ffn)

    return X2

# STACK DE 6 CAMADAS

N = 6

for i in range(N):

    X = encoder_layer(X)

    print("Saida da camada",i+1,":",X.shape)

# RESULTADO FINAL

Z = X

print("\nTensor final Z:")
print(Z)

print("\nShape final:",Z.shape)