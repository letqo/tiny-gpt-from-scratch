"""
Tiny GPT From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_vocab
def build_vocab(text):
    """Return a sorted list of unique characters in text."""
    # TODO: return a sorted list of every unique character in text
    
    voc = sorted(set(text))

    return voc

# Step 2 - build_stoi
def build_stoi(vocab):
    """Return a dict mapping each character in vocab to its index."""
    # TODO: map each character in vocab to its integer position
    stoi = {char : idx for idx, char in enumerate(vocab)}

    return stoi

# Step 3 - build_itos
def build_itos(vocab):
    """Return a dict mapping each index 0..len(vocab)-1 to its character."""
    # TODO: build an int-to-string lookup from the vocab list
    itos = {idx : char for idx, char in enumerate(vocab)}

    return itos

# Step 4 - encode_char
def encode_char(ch, stoi):
    """Return the integer token id for a single character ch using stoi."""
    # TODO: look up ch in the stoi mapping and return its id
    return stoi[ch]

# Step 5 - encode_string
def encode_string(text, stoi):
    """Encode a full string into a list of token ids using stoi."""
    # map each char in text through stoi (via encode_char) into a list of ids

    return [encode_char(ch, stoi) for ch in text]

# Step 6 - decode_int
def decode_int(token_id, itos):
    """Return the single character mapped to token_id by itos."""
    # look up the character for token_id in the itos dict
    
    return itos[token_id]

# Step 7 - decode_ids
def decode_ids(ids, itos):
    """Decode a list of token ids into a string using itos."""
    # map each id through decode_int and join the characters into one string.
    return ''.join(decode_int(idx, itos) for idx in ids)

# Step 8 - make_1d_array (not yet solved)
# TODO: implement

# Step 9 - get_array_shape (not yet solved)
# TODO: implement

# Step 10 - get_array_dtype (not yet solved)
# TODO: implement

# Step 11 - make_2d_zeros (not yet solved)
# TODO: implement

# Step 12 - make_2d_random
import numpy as np

def make_2d_random(rows, cols, seed):
    """Return a (rows, cols) array of uniform floats in [0, 1) seeded by `seed`."""
    # build a seeded RNG and draw a (rows, cols) uniform sample in [0, 1).
    return np.random.default_rng(seed).random((rows, cols))

# Step 13 - index_element (not yet solved)
# TODO: implement

# Step 14 - slice_row (not yet solved)
# TODO: implement

# Step 15 - slice_column (not yet solved)
# TODO: implement

# Step 16 - slice_subblock (not yet solved)
# TODO: implement

# Step 17 - elementwise_add (not yet solved)
# TODO: implement

# Step 18 - elementwise_multiply (not yet solved)
# TODO: implement

# Step 19 - scalar_broadcast_add (not yet solved)
# TODO: implement

# Step 20 - vector_matrix_broadcast_add (not yet solved)
# TODO: implement

# Step 21 - array_exp (not yet solved)
# TODO: implement

# Step 22 - array_log (not yet solved)
# TODO: implement

# Step 23 - sum_all (not yet solved)
# TODO: implement

# Step 24 - sum_axis0 (not yet solved)
# TODO: implement

# Step 25 - sum_axis1 (not yet solved)
# TODO: implement

# Step 26 - max_along_axis (not yet solved)
# TODO: implement

# Step 27 - matmul (not yet solved)
# TODO: implement

# Step 28 - transpose_matrix (not yet solved)
# TODO: implement

# Step 29 - sum_keepdims (not yet solved)
# TODO: implement

# Step 30 - naive_softmax_1d (not yet solved)
# TODO: implement

# Step 31 - softmax_overflow_demo (not yet solved)
# TODO: implement

# Step 32 - stable_softmax_1d (not yet solved)
# TODO: implement

# Step 33 - stable_softmax_2d_rowwise (not yet solved)
# TODO: implement

# Step 34 - read_text_file (not yet solved)
# TODO: implement

# Step 35 - encode_corpus_to_int_array
import numpy as np
def encode_corpus_to_int_array(text, stoi):
    """Convert the corpus string into a 1D NumPy int64 array of token ids."""
    # map every character in text through stoi and return as a 1D int64 array
    return np.array(encode_string(text, stoi), dtype=np.int64)

# Step 36 - pick_split_point
def pick_split_point(n, train_frac):
    """Return integer split index so data[:idx] is train and data[idx:] is val."""
    # compute the integer split index from n and train_frac
    split_idx = (n * train_frac)

    return int(split_idx)

# Step 37 - slice_train_and_val
def slice_train_and_val(data, split_idx):
    """Split a 1D token-id array into (train, val) at split_idx."""
    # return (data[:split_idx], data[split_idx:])
    return data[:split_idx], data[split_idx:]

# Step 38 - pick_block_size
def pick_block_size(default_size):
    """Return the context length (block_size) for training windows."""
    # return an integer block size, at least 1, derived from default_size
    
    return max(1, int(default_size))

# Step 39 - slice_x_at_offset
import numpy as np

def slice_x_at_offset(data, i, block_size):
    """Return the input window data[i : i + block_size]."""
    # extract a single input window of length block_size starting at index i
    return data[i: i + block_size]

# Step 40 - slice_y_at_offset
import numpy as np

def slice_y_at_offset(data, i, block_size):
    """Return the target window of length block_size starting at i+1."""
    # extract the target window Y = data[i+1 : i+1+block_size] shifted by one.
    return data[i + 1: i + 1 + block_size]

# Step 41 - sample_random_batch_offsets
def sample_random_batch_offsets(data_len, block_size, batch_size, rng):
    """Sample batch_size random valid starting offsets for (block_size+1)-windows."""
    # sample batch_size offsets in the valid range for a (block_size+1)-window.
    
    max_offset = data_len - block_size
    return rng.integers(0, max_offset, size=batch_size)

# Step 42 - stack_x_batch
import numpy as np

def stack_x_batch(data, offsets, block_size):
    """Stack per-offset X windows into a 2D batch matrix of shape (B, block_size)."""
    # for each offset, take a length-block_size slice of data and stack them as rows
    stack = [slice_x_at_offset(data, offset, block_size) for offset in offsets]
    return np.stack(stack)

# Step 43 - stack_y_batch
import numpy as np

def stack_y_batch(data, offsets, block_size):
    """Stack per-offset Y windows into a 2D (B, block_size) target matrix."""
    # for each offset, take the length-block_size slice starting at i+1 and stack rows
    stack = [slice_y_at_offset(data, offset, block_size) for offset in offsets]
    return np.stack(stack)

# Step 44 - get_batch
def get_batch(data, block_size, batch_size, rng):
    # package one training batch (X, Y) of shape (batch_size, block_size) from data using rng.
    data_len = len(data)
    offsets = sample_random_batch_offsets(data_len, block_size, batch_size, rng)

    X = stack_x_batch(data, offsets, block_size)
    Y = stack_y_batch(data, offsets, block_size)

    return X, Y

# Step 45 - allocate_count_matrix
import numpy as np

def allocate_count_matrix(vocab_size):
    """Allocate a (V, V) integer zero matrix for bigram counts."""
    # return a (vocab_size, vocab_size) integer array of zeros.
    shape = (vocab_size, vocab_size)

    counts = np.zeros(shape, dtype=int)

    return counts

# Step 46 - loop_fill_counts
import numpy as np

def loop_fill_counts(n_matrix, data):
    """Increment n_matrix[curr, next] for every consecutive pair in data."""
    # walk consecutive (current, next) pairs in data and add 1 to the matching cell
    for i in range(len(data) - 1):
        curr, nxt = data[i], data[i+1]
        n_matrix[curr, nxt] += 1

    return n_matrix

# Step 47 - vectorize_counts_add_at
import numpy as np

def vectorize_counts_add_at(vocab_size, data):
    """Build (V, V) bigram counts from a 1D id array using vectorized scatter-add."""
    # allocate counts, then scatter-add 1 at each (data[:-1], data[1:]) pair
    count_matrix = allocate_count_matrix(vocab_size)
    curr = data[:-1]
    nxt = data[1:]

    np.add.at(count_matrix, (curr, nxt), 1) 

    return count_matrix

# Step 48 - add_one_smoothing
import numpy as np

def add_one_smoothing(n_matrix):
    """Return n_matrix with every entry incremented by 1 (Laplace smoothing)."""
    # apply +1 Laplace smoothing to the bigram count matrix
    return n_matrix + 1

# Step 49 - row_sums_of_counts
def row_sums_of_counts(n_matrix):
    """Return per-row sums of n_matrix with shape (V, 1)."""
    # compute per-row sums of the count matrix as a column vector for normalization.
    row_sum = np.sum(n_matrix, axis=1, keepdims=True)

    return row_sum

# Step 50 - normalize_counts_to_probs
def normalize_counts_to_probs(n_matrix):
    """Normalize a (V, V) count matrix into a row-stochastic probability matrix."""
    # divide each row of n_matrix by its row sum to produce probabilities
    row_sum = row_sums_of_counts(n_matrix)
    probas = n_matrix/row_sum

    return probas

# Step 51 - sample_next_token
def sample_next_token(p_matrix, current_id, rng):
    """Sample the next token id from P[current_id] using rng."""
    # draw one categorical sample from the row of p_matrix at current_id

    nxt_token = rng.choice(len(p_matrix[current_id]), p=p_matrix[current_id])

    return int(nxt_token)

# Step 52 - generate_sequence
def generate_sequence(p_matrix, start_id, length, rng):
    """Autoregressively sample `length` token ids from a bigram matrix, starting with `start_id`."""
    # build a length-L int array starting at start_id, then sample each next id from p_matrix
    seq = [start_id]
    for _ in range(length - 1):
        idx = seq[-1]
        seq.append(sample_next_token(p_matrix, idx, rng))
    return np.array(seq)

# Step 53 - decode_generated_sequence
def decode_generated_sequence(ids, itos):
    """Decode a generated 1D array/list of token ids into a string via itos."""
    # turn ids into a readable string using itos
    return decode_ids(ids, itos)

# Step 54 - log_prob_of_pair
import numpy as np
def log_prob_of_pair(p_matrix, current_id, next_id):
    """Return the log probability of a single (current, next) bigram."""
    # pick out P[current_id, next_id] and return its natural log
    return np.log(p_matrix[current_id, next_id])

# Step 55 - sum_negative_log_probs
def sum_negative_log_probs(p_matrix, data):
    #  sum the negative log probabilities of all consecutive bigrams in data
    sum_neg_log_prob = 0

    for i in range(len(data) - 1):
        curr = data[i]
        nxt = data[i+1]
        sum_neg_log_prob += - log_prob_of_pair(p_matrix, curr, nxt)

    return sum_neg_log_prob

# Step 56 - average_nll
def average_nll(p_matrix, data):
    # return mean negative log likelihood per bigram over consecutive pairs in data.
    return sum_negative_log_probs(p_matrix, data)/(len(data) - 1)

# Step 57 - initialize_w_random (not yet solved)
# TODO: implement

# Step 58 - scale_w_small (not yet solved)
# TODO: implement

# Step 59 - one_hot_encode_batch (not yet solved)
# TODO: implement

# Step 60 - forward_logits_onehot (not yet solved)
# TODO: implement

# Step 61 - observe_lookup_equivalence (not yet solved)
# TODO: implement

# Step 62 - forward_logits_lookup
def forward_logits_lookup(w, ids):
    """Return logits (B, V) by gathering rows of w at positions ids."""
    # return the logits for a batch of token ids by direct row lookup into W.
    return w[ids]

# Step 63 - logits_to_probs_rowwise
import numpy as np

def logits_to_probs_rowwise(logits):
    # convert a (B, V) logits matrix into a row-wise probability matrix
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_diff_logits = np.exp(logits - max_logits)
    p_matrix = exp_diff_logits/np.sum(exp_diff_logits, axis=1, keepdims=True)
    return p_matrix

# Step 64 - gather_correct_token_probs (not yet solved)
# TODO: implement

# Step 65 - cross_entropy_loss
import numpy as np

def cross_entropy_loss(probs, targets):
    """Mean negative log-likelihood over a batch."""
    # gather correct-token probs, take log, average the negatives
    rows = np.arange(len(targets))
    return np.mean(- np.log(probs[rows, targets]))

# Step 66 - derive_dlogits_on_paper (not yet solved)
# TODO: implement

# Step 67 - compute_dlogits
def compute_dlogits(probs, targets):
    """Gradient of mean cross-entropy w.r.t. logits. probs: (B,V), targets: (B,)."""
    # return dL/dlogits of shape (B, V) averaged over the batch.
    rows = np.arange(len(targets))
    grad = probs.copy()
    grad[rows, targets] -= 1
    return grad/len(probs)

# Step 68 - derive_dw_on_paper (not yet solved)
# TODO: implement

# Step 69 - compute_dw_scatter_add
import numpy as np

def compute_dw_scatter_add(ids, dlogits, vocab_size):
    """Scatter-add dlogits rows into dW at positions given by ids."""
    # build a (vocab_size, vocab_size) dW and accumulate dlogits[b] into row ids[b].
    dw = np.zeros((vocab_size, dlogits.shape[1]))
    np.add.at(dw, ids, dlogits)
    return dw

# Step 70 - sgd_update_w
import numpy as np

def sgd_update_w(w, dw, learning_rate):
    """Apply one SGD step: return w - learning_rate * dw as a new array."""
    # subtract the scaled gradient from the weights and return the new matrix
    new_w = w - learning_rate * dw

    return new_w

# Step 71 - run_one_training_step
def run_one_training_step(w, ids, targets, learning_rate):
    """Run forward, loss, backward, and SGD update once. Return {'w': new_w, 'loss': float}."""
    # chain the upstream forward/loss/backward/update helpers into one step
    logits = forward_logits_lookup(w, ids)
    p_matrix = logits_to_probs_rowwise(logits)
    loss = cross_entropy_loss(p_matrix, targets)
    dlogits = compute_dlogits(p_matrix, targets)
    dw = compute_dw_scatter_add(ids, dlogits, w.shape[0])
    new_w = sgd_update_w(w, dw, learning_rate)

    return {'w': new_w, 'loss': float(loss)}

# Step 72 - train_neural_bigram_loop (not yet solved)
# TODO: implement

# Step 73 - sample_from_neural_bigram (not yet solved)
# TODO: implement

# Step 74 - linear_forward (not yet solved)
# TODO: implement

# Step 75 - derive_dx_on_paper (not yet solved)
# TODO: implement

# Step 76 - derive_linear_dw_on_paper (not yet solved)
# TODO: implement

# Step 77 - linear_backward_dx (not yet solved)
# TODO: implement

# Step 78 - linear_backward_dw (not yet solved)
# TODO: implement

# Step 79 - bias_add_forward (not yet solved)
# TODO: implement

# Step 80 - bias_add_backward_db (not yet solved)
# TODO: implement

# Step 81 - relu_forward (not yet solved)
# TODO: implement

# Step 82 - relu_backward (not yet solved)
# TODO: implement

# Step 83 - softmax_cross_entropy_backward (not yet solved)
# TODO: implement

# Step 84 - layernorm_forward_mean (not yet solved)
# TODO: implement

# Step 85 - layernorm_forward_variance (not yet solved)
# TODO: implement

# Step 86 - layernorm_forward_normalize (not yet solved)
# TODO: implement

# Step 87 - layernorm_forward_affine
def layernorm_forward_affine(x, gamma, beta, eps):
    """Run LayerNorm forward over rows of x with affine params gamma, beta."""
    # normalize each row to zero mean / unit variance, then apply gamma and beta.
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    y = gamma * x_hat + beta
    cache = {'x': x, 'x_hat': x_hat, 'mean': mean, 'var': var,
             'gamma': gamma, 'eps': eps}
    return {'y': y, 'cache': cache}

# Step 88 - layernorm_backward_subtract_mean (not yet solved)
# TODO: implement

# Step 89 - layernorm_backward_divide_std (not yet solved)
# TODO: implement

# Step 90 - layernorm_backward_full (not yet solved)
# TODO: implement

# Step 91 - layernorm_backward_implementation (not yet solved)
# TODO: implement

# Step 92 - create_token_embedding
def create_token_embedding(vocab_size, d_model, scale=0.02):
    """Initialize the token embedding matrix E of shape (vocab_size, d_model)."""
    # return a (vocab_size, d_model) array of small random values controlled by scale
    return np.random.randn(vocab_size, d_model) * scale

# Step 93 - token_embedding_forward
def token_embedding_forward(token_ids, embedding_matrix):
    """Look up token embeddings for a batch of integer token ids.

    Inputs:
        token_ids: ndarray of shape (B, T), dtype int
        embedding_matrix: ndarray of shape (V, d_model)
    Returns:
        out: ndarray of shape (B, T, d_model)
        cache: dict with keys 'token_ids', 'vocab_size'
    """
    # look up the embedding row for each token id and build the cache
    out = embedding_matrix[token_ids]
    cache = {'token_ids': token_ids, 'vocab_size': len(embedding_matrix)}

    return out, cache

# Step 94 - token_embedding_backward (not yet solved)
# TODO: implement

# Step 95 - create_positional_embedding
def create_positional_embedding(block_size, d_model, scale=0.02):
    """Initialize the learned positional embedding matrix P of shape (block_size, d_model)."""
    # build a (block_size, d_model) matrix of small random values scaled by `scale`
    return np.random.rand(block_size, d_model) * scale

# Step 96 - slice_positional_embedding
import numpy as np

def slice_positional_embedding(positional_matrix, seq_len):
    """Return the first seq_len rows of the positional embedding matrix."""
    # return the leading seq_len rows of positional_matrix as a (seq_len, d_model) array.
    return positional_matrix[:seq_len]

# Step 97 - add_token_and_positional_embeddings
def add_token_and_positional_embeddings(token_emb, pos_emb):
    """Sum token embeddings (B,T,d_model) and positional embeddings (T,d_model)."""
    # combine token and positional embeddings into a single (B,T,d_model) tensor
    return token_emb + pos_emb

# Step 98 - embedding_sum_backward (not yet solved)
# TODO: implement

# Step 99 - create_qkv_projections
def create_qkv_projections(d_model, d_head, scale=0.02):
    # return a dict with 'Wq','Wk','Wv', each of shape (d_model, d_head)
    Wk = np.random.default_rng(1).random((d_model, d_head)) * scale
    Wv = np.random.default_rng(2).random((d_model, d_head)) * scale
    Wq = np.random.default_rng(0).random((d_model, d_head)) * scale

    return {'Wk': Wk, 'Wq': Wq, 'Wv': Wv}

# Step 100 - compute_query
import numpy as np

def compute_query(x, w_q):
    """Project x (B, T, d_model) into queries Q (B, T, d_head) using w_q."""
    # project x into the query space using w_q
    q = x @ w_q
    return q

# Step 101 - compute_key
def compute_key(x, w_k):
    """Project x through Wk to get keys K of shape (B, T, d_head)."""
    # project the (B, T, d_model) input through w_k to produce (B, T, d_head) keys.
    return x @ w_k

# Step 102 - compute_value
def compute_value(x, w_v):
    # project x of shape (B, T, d_model) by w_v of shape (d_model, d_head)
    return x @ w_v

# Step 103 - compute_attention_scores
import numpy as np

def compute_attention_scores(q, k):
    """Return raw attention scores Q @ K^T with shape (B, T, T)."""
    # compute raw attention scores Q @ K^T per batch element
    k_transpose = k.transpose(0, 2, 1)
    return q @ k_transpose

# Step 104 - scale_attention_scores
import numpy as np

def scale_attention_scores(scores, d_head):
    """Rescale (B, T, T) attention scores by a function of d_head."""
    # rescale the scores so their variance does not grow with d_head.
    rescl_scores = scores/np.sqrt(d_head)
    return rescl_scores

# Step 105 - build_causal_mask
import numpy as np

def build_causal_mask(seq_len):
    """Return a (seq_len, seq_len) boolean lower-triangular mask."""
    # build a (T, T) boolean mask where True marks allowed (query, key) pairs
    return np.tril(np.ones((seq_len, seq_len))).astype('bool')

# Step 106 - apply_causal_mask
import numpy as np

def apply_causal_mask(scaled_scores, causal_mask):
    """Replace future positions in scaled_scores with -inf using causal_mask."""
    # return a (B,T,T) array where positions with causal_mask False are -inf...
    return np.where(causal_mask, scaled_scores, - np.inf)

# Step 107 - softmax_attention_weights
import numpy as np

def softmax_attention_weights(masked_scores):
    """Row-wise stable softmax over the last axis of (B, T, T) scores."""
    # apply numerically stable softmax along the last axis of masked_scores
    maxi = np.max(masked_scores, axis=-1, keepdims=True)
    diff = np.exp(masked_scores - maxi)
    return diff/np.sum(diff, axis=-1, keepdims=True)

# Step 108 - attention_weighted_values
import numpy as np

def attention_weighted_values(attn, v):
    """Combine attention weights with values: out = attn @ V.

    attn: (B, T, T) softmaxed attention weights
    v:    (B, T, d_head) value vectors
    returns: (B, T, d_head)
    """
    # mix the value vectors using the attention weights
    return attn @ v

# Step 109 - apply_output_projection
import numpy as np

def apply_output_projection(attn_out, w_o):
    """Project attention output (B,T,d_head) through Wo (d_head,d_model)."""
    # return attn_out projected through w_o to shape (B, T, d_model)
    return attn_out @ w_o

# Step 110 - output_projection_backward (not yet solved)
# TODO: implement

# Step 111 - attention_value_backward (not yet solved)
# TODO: implement

# Step 112 - masked_softmax_backward (not yet solved)
# TODO: implement

# Step 113 - scale_scores_backward (not yet solved)
# TODO: implement

# Step 114 - qk_scores_backward (not yet solved)
# TODO: implement

# Step 115 - qkv_projection_backward (not yet solved)
# TODO: implement

# Step 116 - choose_attention_head_config
def choose_attention_head_config(d_model, n_heads):
    """Return a config dict {'n_heads', 'd_head', 'd_model'} for multi-head attention."""
    # split d_model into n_heads equal-sized d_head chunks and return the config dict
    if d_model%n_heads != 0:
        raise ValueError("not evenly divided")
    
    return {'n_heads':n_heads, 'd_head':d_model//n_heads, 'd_model': d_model}

# Step 117 - create_multihead_qkv_projections
def create_multihead_qkv_projections(d_model, scale=0.02):
    """Initialize Wq, Wk, Wv as (d_model, d_model) matrices for multi-head attention."""
    # build a dict with keys 'Wq', 'Wk', 'Wv', each a scaled (d_model, d_model) random matrix
    return {
        'Wq': make_2d_random(d_model, d_model, 0) * scale,
        'Wk': make_2d_random(d_model, d_model, 1) * scale,
        'Wv': make_2d_random(d_model, d_model, 2) * scale
    }

# Step 118 - create_multihead_output_projection
def create_multihead_output_projection(d_model, scale=0.02):
    """Initialize Wo of shape (d_model, d_model) for multi-head attention output projection."""
    # build a (d_model, d_model) random matrix and scale it down by `scale`.
    return make_2d_random(d_model, d_model, 0) * scale

# Step 119 - reshape_to_heads
import numpy as np

def reshape_to_heads(x, n_heads, d_head):
    """Reshape (B, T, d_model) into (B, T, n_heads, d_head)."""
    # split the last dimension of x into n_heads chunks of size d_head
    rows, cols, _ = x.shape
    return x.reshape(rows, cols, n_heads, d_head)

# Step 120 - transpose_heads_to_front
import numpy as np

def transpose_heads_to_front(x_heads):
    """Transpose (B, T, n_heads, d_head) to (B, n_heads, T, d_head)."""
    # move the heads axis in front of the time axis
    return x_heads.transpose(0, 2, 1, 3)

# Step 121 - get_multihead_n_heads
def get_multihead_n_heads(config):
    # return the number of attention heads stored in the multi-head config dict.
    return config['n_heads']

# Step 122 - get_multihead_sequence_length
import numpy as np

def get_multihead_sequence_length(x):
    """Return T from x of shape (B, T, d_model)."""
    # return the sequence length T from the (B, T, d_model) tensor.
    _, T, _ = x.shape
    return T

# Step 123 - compute_d_head
def compute_d_head(d_model, n_heads):
    # return the per-head dimension d_head for multi-head attention.
    return choose_attention_head_config(d_model, n_heads)['d_head']

# Step 124 - multihead_masked_softmax_scores
def multihead_masked_softmax_scores(scores, mask):
    """Apply causal mask and row-wise softmax to multi-head attention scores.

    Args:
        scores: ndarray of shape (B, n_heads, T, T)
        mask:   ndarray of shape (T, T), True where positions are kept

    Returns:
        weights: ndarray of shape (B, n_heads, T, T)
    """
    # mask future positions then row-wise softmax over the last axis
    masked_scores = apply_causal_mask(scores, mask)
    maxi = np.max(masked_scores, axis=-1, keepdims=True)
    diff = np.exp(masked_scores - maxi)
    return diff/np.sum(diff, axis=-1, keepdims=True)

# Step 125 - multihead_weighted_sum
import numpy as np

def multihead_weighted_sum(weights, v_heads):
    """Compute per-head attention output as weights @ V across all heads."""
    # combine attention weights with values across heads
    return weights @ v_heads

# Step 126 - transpose_heads_to_back
def transpose_heads_to_back(x_heads):
    # move the heads axis back so the result has shape (B, T, n_heads, d_head).
    return x.transpose(0, 2, 1, 3)

# Step 127 - get_multihead_output_sequence_length
def get_multihead_output_sequence_length(x_heads_back):
    """Return T from a (B, T, n_heads, d_head) tensor."""
    # read the sequence-length dimension from x_heads_back's shape
    _, T, _, _ = x_heads_back.shape
    return T

# Step 128 - merge_heads_to_d_model
import numpy as np

def merge_heads_to_d_model(x_heads_back):
    """Reshape (B, T, n_heads, d_head) into (B, T, d_model)."""
    # collapse the last two axes into a single d_model axis
    B, T, n_heads, d_head = x_heads_back.shape
    d_model = n_heads * d_head
    return x_heads_back.reshape(B, T, d_model)

# Step 129 - multihead_output_projection_forward
def multihead_output_projection_forward(merged, w_out, b_out):
    """Project the merged multi-head output through the output linear layer.

    Inputs:
      merged: (B, T, d_model)
      w_out:  (d_model, d_model)
      b_out:  (d_model,)
    Returns dict with keys {'out', 'cache'}; cache holds {'merged', 'w_out'}.
    """
    # project merged through w_out, add b_out, and stash inputs in the cache.
    out = merged @ w_out + b_out
    cache = {'merged': merged, 'w_out': w_out}

    return {'out': out, 'cache': cache}

# Step 130 - multihead_reshape_transpose_backward (not yet solved)
# TODO: implement

# Step 131 - ffn_linear_one_forward
def ffn_linear_one_forward(x, w1, b1):
    """First FFN linear: lift (B, T, d_model) up to (B, T, d_ff) and add bias."""
    # apply the first FFN linear that expands d_model to d_ff
    h1 = x @ w1 + b1
    return {'h1': h1, 'cache':{'w1':w1, 'x':x}}

# Step 132 - ffn_activation_forward
def ffn_activation_forward(h1):
    """Apply ReLU to FFN hidden pre-activations.

    Args:
        h1: ndarray of shape (B, T, d_ff)

    Returns:
        a1: ndarray of shape (B, T, d_ff)
        cache: dict with key 'h1'
    """
    # apply ReLU activation in the FFN hidden layer and cache h1
    a1 = np.maximum(h1, 0)
    cache = {'h1': h1}
    return a1, cache

# Step 133 - ffn_linear_two_forward
def ffn_linear_two_forward(a1, w2, b2):
    # project a1 (B, T, d_ff) down to (B, T, d_model) using w2 and b2, return h2 and cache
    h2 = a1 @ w2 + b2
    cache = {'a1': a1, 'w2':w2}
    return {'h2': h2, 'cache':cache}

# Step 134 - ffn_backward (not yet solved)
# TODO: implement

# Step 135 - residual_forward
def residual_forward(x, sublayer_out):
    """Return x + sublayer_out for a residual connection."""
    # add the sublayer output to its input to form a residual connection.
    return sublayer_out + x

# Step 136 - residual_backward (not yet solved)
# TODO: implement

# Step 137 - pre_layernorm_sublayer_forward
def pre_layernorm_sublayer_forward(x, ln_params, sublayer_fn, sublayer_params):
    # apply LayerNorm to x, run sublayer_fn on the result, then residual-add back to x.
    ln = layernorm_forward_affine(x, ln_params['gamma'], ln_params['beta'], 1e-5)
    sub = sublayer_fn(ln['y'], sublayer_params)
    y = residual_forward(x, sub['y'])
    cache = {'x': x, 'ln_cache': ln['cache'], 'sublayer_cache': sub['cache']}
    return {'y': y, 'cache': cache}

# Step 138 - transformer_block_forward
def attention_sublayer(x, params):
    """Causal multi-head self-attention."""
    B, T, d_model = x.shape
    n_heads = params['n_heads']
    d_head = d_model // n_heads

    def split(z):
        return z.reshape(B, T, n_heads, d_head).transpose(0, 2, 1, 3)

    q = split(x @ params['Wq'])
    k = split(x @ params['Wk'])
    v = split(x @ params['Wv'])

    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(d_head)
    mask = np.tril(np.ones((T, T))).astype(bool)
    scores = np.where(mask, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights = weights / weights.sum(axis=-1, keepdims=True)
    merged = (weights @ v).transpose(0, 2, 1, 3).reshape(B, T, d_model)

    proj = multihead_output_projection_forward(merged, params['Wo'], params['bo'])
    cache = {'x': x, 'q': q, 'k': k, 'v': v, 'weights': weights, 'proj_cache': proj['cache']}
    return {'y': proj['out'], 'cache': cache}


def ffn_sublayer(x, params):
    """Position-wise feed-forward network."""
    one = ffn_linear_one_forward(x, params['w1'], params['b1'])
    a1, act_cache = ffn_activation_forward(one['h1'])
    two = ffn_linear_two_forward(a1, params['w2'], params['b2'])
    cache = {'one': one['cache'], 'act': act_cache, 'two': two['cache']}
    return {'y': two['h2'], 'cache': cache}

def transformer_block_forward(x, block_params):
    """Run one pre-LN Transformer block forward.

    Args:
        x: ndarray of shape (B, T, d_model).
        block_params: dict with keys 'ln1', 'attn', 'ln2', 'ffn'.

    Returns:
        dict with 'y' (B, T, d_model) and 'cache' with keys
        'attn_branch' and 'ffn_branch'.
    """
    # compose pre-LN attention sublayer then pre-LN FFN sublayer with residuals
    attn = pre_layernorm_sublayer_forward(x, block_params['ln1'], attention_sublayer, block_params['attn'])
    ffn = pre_layernorm_sublayer_forward(
    attn['y'], block_params['ln2'], ffn_sublayer, block_params['ffn'])
    return {'y': ffn['y'],
            'cache': {'attn_branch': attn['cache'], 'ffn_branch': ffn['cache']}}

# Step 139 - transformer_block_backward (not yet solved)
# TODO: implement

# Step 140 - stack_transformer_blocks (not yet solved)
# TODO: implement

# Step 141 - forward_through_all_blocks (not yet solved)
# TODO: implement

# Step 142 - backward_through_all_blocks (not yet solved)
# TODO: implement

# Step 143 - final_layernorm_forward (not yet solved)
# TODO: implement

# Step 144 - lm_head_linear_forward (not yet solved)
# TODO: implement

# Step 145 - full_model_forward (not yet solved)
# TODO: implement

# Step 146 - full_model_backward (not yet solved)
# TODO: implement

# Step 147 - initialize_adam_moments (not yet solved)
# TODO: implement

# Step 148 - initialize_adam_step_counter (not yet solved)
# TODO: implement

# Step 149 - adam_increment_step (not yet solved)
# TODO: implement

# Step 150 - adam_update_first_moment (not yet solved)
# TODO: implement

# Step 151 - adam_update_second_moment (not yet solved)
# TODO: implement

# Step 152 - adam_bias_correction (not yet solved)
# TODO: implement

# Step 153 - adam_parameter_update (not yet solved)
# TODO: implement

# Step 154 - wire_full_training_loop (not yet solved)
# TODO: implement

# Step 155 - logging_and_validation_loss (not yet solved)
# TODO: implement

# Step 156 - encode_prompt (not yet solved)
# TODO: implement

# Step 157 - crop_context_to_block_size (not yet solved)
# TODO: implement

# Step 158 - forward_to_get_logits (not yet solved)
# TODO: implement

# Step 159 - take_last_position_logits (not yet solved)
# TODO: implement

# Step 160 - apply_temperature (not yet solved)
# TODO: implement

# Step 161 - top_k_filter (not yet solved)
# TODO: implement

# Step 162 - softmax_to_probs (not yet solved)
# TODO: implement

# Step 163 - sample_one_token (not yet solved)
# TODO: implement

# Step 164 - append_token_to_sequence (not yet solved)
# TODO: implement

# Step 165 - generation_loop_for_n_steps (not yet solved)
# TODO: implement

# Step 166 - decode_final_sequence (not yet solved)
# TODO: implement

