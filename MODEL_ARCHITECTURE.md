# LSTM summarizer architecture

## Shared encoder and decoder

Both LSTM variants use the same word-level tokenizer, vocabulary, encoder, decoder state, and additive attention. Text is lowercased and tokenized into words and punctuation with a regular expression. The vocabulary is built from the selected training subset, capped at 30,000 entries, and reserves IDs for PAD, UNK, BOS, and EOS.

### Encoder

1. Source token IDs are mapped to 256-dimensional learned embeddings.
2. Dropout is applied to embeddings. The configured default dropout is 0.3.
3. A single-layer bidirectional LSTM processes the source sequence. Each direction has hidden size 256, giving 512-dimensional encoder output vectors.
4. The forward and backward final hidden states and cell states are concatenated. Separate linear layers and tanh initialize the decoder hidden and cell states.
5. Packed sequences skip padded source positions. The attention mask also excludes padding from attention probabilities.

### Decoder and additive attention

The decoder is one LSTMCell with hidden size 256. At each target step:

1. The previous target token is embedded into 256 dimensions.
2. Additive attention combines every 512-dimensional encoder output with the 256-dimensional decoder hidden state. A linear layer maps the 768-dimensional concatenation to 256 dimensions, tanh is applied, and a scalar linear projection produces an energy for each source position.
3. Masked softmax converts energies to attention weights. Their weighted sum of encoder outputs is a 512-dimensional context vector.
4. The decoder cell consumes the token embedding concatenated with context, for a 768-dimensional input.
5. The output layer receives the 256-dimensional decoder hidden state concatenated with the 512-dimensional context. Its linear projection produces vocabulary logits. Softmax gives the ordinary LSTM's token distribution.

## Ordinary attention LSTM

During training the decoder uses teacher forcing. At each step it receives the reference's previous token and learns to predict the next token with cross-entropy loss. PAD targets are ignored. Gradient norm is clipped to 1.0. Generation uses greedy argmax decoding, stops at EOS, and is capped at 64 output tokens by default. PAD, UNK, and BOS are prohibited during generation.

## Pointer-generator variant

The pointer-generator keeps the same encoder, attention, and decoder. It adds a one-unit linear layer and sigmoid gate at every decoder step.

- Inputs to the gate are the decoder hidden state (256), source context (512), and previous token embedding (256), concatenated to 1,024 dimensions.
- Sigmoid gives p_generate, the probability of generating from the fixed vocabulary.
- The generation distribution is softmax over the 30,000 vocabulary logits.
- The copy distribution is the attention distribution over source positions. scatter_add transfers each source position's attention weight to that token's output ID. Repeated source words accumulate copy probability.
- The final output distribution is p_generate times the vocabulary distribution plus (1 - p_generate) times the copy distribution.
- Each batch receives temporary extended IDs for source words outside the fixed vocabulary. The copy path can therefore preserve a source name or other rare token exactly. An OOV reference token can be trained as an extended target when it occurs in its own article. During decoder feedback, an extended token maps to UNK for the embedding lookup.
- Training minimizes negative log likelihood of the mixed distribution plus coverage loss. Coverage accumulates prior attention over source positions. At each target step, the penalty is the sum of the elementwise minimum between current attention and prior coverage, averaged over non-padding target steps. The default coverage weight is 1.0.

The pointer gate and copy distribution add work and temporary batch-specific OOV bookkeeping. They do not guarantee factual selection, and coverage loss penalizes repeated source attention rather than every repeated output phrase.

## Training and checkpoint behavior

Training defaults to a deterministic 30,000-record subset of the full training split. It uses the full saved validation split, CUDA by default, batch size 128, source limit 400, target limit 64, Adam, learning rate 0.002, and up to 20 epochs. Early stopping tracks validation objective with patience 3 and minimum improvement 0.001. The selected architecture and settings are recorded in the checkpoint. The ordinary LSTM and pointer-generator use separate run directories.

## Architecture diagram

```mermaid
flowchart TD
    A[Article text] --> B[Lowercase word and punctuation tokenizer]
    B --> C[Token IDs and padding mask]
    C --> D[Embedding 256 plus dropout]
    D --> E[One-layer bidirectional LSTM, hidden 256 per direction]
    E --> F[Encoder outputs 512]
    E --> G[Concatenate final forward and backward states]
    G --> H[Linear projections plus tanh]
    H --> I[Decoder hidden and cell state 256]
    J[Previous summary token] --> K[Embedding 256]
    K --> L[LSTMCell decoder, hidden 256]
    I --> L
    F --> M[Additive attention, linear 768 to 256, tanh, score]
    L --> M
    M --> N[Masked softmax attention]
    N --> O[Weighted source context 512]
    O --> L
    L --> P[Hidden 256 plus context 512]
    P --> Q[Linear to 30000 vocabulary logits]
    Q --> R[Softmax vocabulary distribution]
    N --> S[Copy attention to source token IDs]
    P --> T[Concatenate hidden, context, previous embedding]
    T --> U[Linear plus sigmoid p_generate]
    R --> V[Mix generate and copy distributions]
    S --> V
    U --> V
    V --> W[Next summary token]
```

## Limitations and intended comparison

This is a from-scratch word-level recurrent summarizer. It has no pretrained semantic knowledge. A fixed 400-token source window can omit later facts. Greedy decoding can repeat phrases even when coverage discourages repeated attention. The pointer-generator branch adds exact source copying for OOV tokens, while preserving the ordinary LSTM checkpoint as the comparison baseline.
