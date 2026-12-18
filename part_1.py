"""Following one token through Gemma 4 on my Mac Studio - Part 1

All code from the post, in order. Tested with mlx==0.32.5 and mlx-lm==0.32.2.
Run: python part_1.py
"""

# ======================================================================
# Building a toy Gemma 4 in memory
# ======================================================================
import mlx.core as mx
from mlx_lm.models import gemma4_text

mx.random.seed(0)  # same random weights on every run, so your output matches mine

args = gemma4_text.ModelArgs(
    model_type="gemma4_text",
    # 1. Core Transformer dimensions (the boxes on the map)
    vocab_size=512,          # the model knows 512 different tokens
    hidden_size=128,         # every token becomes a vector of 128 numbers
    num_hidden_layers=6,     # 6 Transformer layers (the real 26B-A4B has 30)
    intermediate_size=256,   # the FFN widens 128 -> 256, then back to 128
    num_attention_heads=4,   # attention splits its work into 4 heads...
    head_dim=32,             # ...of 32 numbers each
    # 2. Gemma 4 attention: alternating sliding and full layers
    num_key_value_heads=2,
    global_head_dim=64,
    num_global_key_value_heads=1,
    attention_k_eq_v=True,
    sliding_window=16,
    sliding_window_pattern=3,  # layers: s, s, F, s, s, F
    # 3. Gemma 4 Mixture of Experts (MoE), running next to the dense FFN
    enable_moe_block=True,
    num_experts=4,
    top_k_experts=2,
    moe_intermediate_size=64,
    # 4. Extra Gemma 4 features we switch off for now
    num_kv_shared_layers=0,
    hidden_size_per_layer_input=0,
    vocab_size_per_layer_input=512,
)

model = gemma4_text.Model(args)
mx.eval(model.parameters())  # MLX is lazy: this is when the weights actually get allocated

# ======================================================================
# Two kinds of attention layers
# ======================================================================
for i, layer in enumerate(model.layers):
    attn = layer.self_attn
    # Linear weights in MLX are stored as (out_features, in_features)
    q_shape = tuple(attn.q_proj.weight.shape)
    k_shape = tuple(attn.k_proj.weight.shape)
    o_shape = tuple(attn.o_proj.weight.shape)
    # Full layers drop v_proj when attention_k_eq_v=True and reuse K as V
    v_proj = getattr(attn, "v_proj", None)
    v_shape = tuple(v_proj.weight.shape) if v_proj is not None else "reuses K"
    print(f"Layer {i} | Q={q_shape} | K={k_shape} | V={v_shape} | O={o_shape}")

# ======================================================================
# Step 1: Text to token IDs
# ======================================================================
vocab = {"<bos>": 2, "The": 10, "cat": 42, "sat": 7}
prompt = ["<bos>", "The", "cat", "sat"]

# The outer list adds the batch dimension -> shape (batch=1, seq_len=4)
tokens = mx.array([[vocab[t] for t in prompt]])
print("Input token IDs:", tokens.tolist(), "| shape:", tuple(tokens.shape))

# ======================================================================
# Step 2: Token embedding, (1, 4) → (1, 4, 128)
# ======================================================================
h = model.model.embed_tokens(tokens)
h = h * (args.hidden_size ** 0.5)  # Gemma scales embeddings by sqrt(hidden_size)
h_emb = h                          # kept for peeking inside a layer later
print("After embedding:", tuple(h.shape))

# ======================================================================
# Step 3: Through all 6 layers (and filling the KV cache)
# ======================================================================
from mlx_lm.models.base import create_attention_mask

# One cache per layer: RotatingKVCache for sliding layers, KVCache for full layers
caches = model.make_cache()

for i, (layer, cache) in enumerate(zip(model.layers, caches)):
    # Causal mask: each token sees only itself and earlier tokens
    mask = create_attention_mask(h, cache)
    # Attention + FFN. gemma4_text layers return a tuple, so unpack the tensor
    h, *_ = layer(h, mask=mask, cache=cache)

    k_buf = cache.state[0]  # the backing K buffer; offset = tokens seen so far
    print(f"Layer {i} | hidden={tuple(h.shape)} | "
          f"cache={type(cache).__name__:<15} | offset={cache.offset} | K_buf={tuple(k_buf.shape)}")

# ======================================================================
# Peeking inside layer(...)
# ======================================================================
def run_layer(layer, x, mask):
    # 1. Attention half: norm -> attention -> norm -> add to the residual stream
    residual = x
    a, *_ = layer.self_attn(layer.input_layernorm(x), mask)
    x = residual + layer.post_attention_layernorm(a)

    # 2. FFN half: the dense MLP and the MoE experts run side by side
    residual = x
    dense = layer.post_feedforward_layernorm_1(
        layer.mlp(layer.pre_feedforward_layernorm(x)))
    expert_ids, expert_w = layer.router(x)  # the router picks 2 of 4 experts per token
    moe = layer.post_feedforward_layernorm_2(
        layer.experts(layer.pre_feedforward_layernorm_2(x), expert_ids, expert_w))
    x = residual + layer.post_feedforward_layernorm(dense + moe)

    # 3. A learned per-layer scale
    return x * layer.layer_scalar, expert_ids, expert_w

layer0 = model.layers[0]
mask = create_attention_mask(h_emb, None)
mine, expert_ids, expert_w = run_layer(layer0, h_emb, mask)
ref, *_ = layer0(h_emb, mask=mask)
print("matches layer():", mx.allclose(mine, ref, atol=1e-5).item())

for tok, ids, w in zip(prompt, expert_ids[0].tolist(), expert_w[0].tolist()):
    print(f"{tok:>6} ->", ", ".join(f"E{i} ({wt:.2f})" for i, wt in sorted(zip(ids, w))))

# ======================================================================
# The FFN block: dense MLP plus Mixture of Experts
# ======================================================================
from mlx.utils import tree_flatten

def count(module):
    return sum(v.size for _, v in tree_flatten(module.parameters()))

parts = {"attention": 0, "dense FFN": 0, "MoE experts": 0, "router": 0}
for layer in model.layers:
    parts["attention"] += count(layer.self_attn)
    parts["dense FFN"] += count(layer.mlp)
    parts["MoE experts"] += count(layer.experts)
    parts["router"] += count(layer.router)
parts["embedding"] = count(model.model.embed_tokens)

total = count(model)
for name, n in parts.items():
    print(f"{name:<12} {n:>9,}  {n / total:6.1%}")
print(f"{'total':<12} {total:>9,}")

# ======================================================================
# Attention by hand (optional)
# ======================================================================
attn = layer0.self_attn
x = layer0.input_layernorm(h_emb)
B, L, _ = x.shape

q = attn.q_norm(attn.q_proj(x).reshape(B, L, 4, 32))  # 4 query heads
k = attn.k_norm(attn.k_proj(x).reshape(B, L, 2, 32))  # 2 KV heads (GQA)
v = attn.v_norm(attn.v_proj(x).reshape(B, L, 2, 32))
q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))  # (B, heads, L, 32)
q, k = attn.rope(q), attn.rope(k)                      # RoPE adds position information
k, v = mx.repeat(k, 2, axis=1), mx.repeat(v, 2, axis=1)  # each KV head serves 2 query heads

scores = (q @ k.transpose(0, 1, 3, 2)) * attn.scale      # scale is 1.0 in Gemma 4
causal = mx.triu(mx.full((L, L), -mx.inf), k=1)          # hide future tokens
weights = mx.softmax(scores + causal, axis=-1)           # (1, 4, 4, 4)

out = (weights @ v).transpose(0, 2, 1, 3).reshape(B, L, -1)  # concat heads -> (1, 4, 128)
out = attn.o_proj(out)

ref_attn, *_ = attn(x, create_attention_mask(x, None))
print("matches self_attn:", mx.allclose(out, ref_attn, atol=1e-5).item())
print(" " * 6 + "".join(f"{t:>8}" for t in prompt))
for t, row in zip(prompt, weights[0, 0].tolist()):
    print(f"{t:>6}" + "".join(f"{w:8.2f}" for w in row))

# ======================================================================
# Step 4: Predicting the next token
# ======================================================================
h = model.model.norm(h)

# Weight tying: Gemma reuses the embedding matrix (512, 128) as the LM head
logits = model.model.embed_tokens.as_linear(h)
logits = mx.tanh(logits / 30.0) * 30.0  # Gemma 4 soft-caps logits to the range (-30, 30)
print("Full logits shape:", tuple(logits.shape))

next_token_logits = logits[:, -1, :]
probs = mx.softmax(next_token_logits, axis=-1)
next_token = mx.argmax(probs, axis=-1)
mx.eval(next_token, probs)  # run the lazy MLX graph

print("Next-token logits shape:", tuple(next_token_logits.shape))
print("Probabilities sum:      ", round(probs.sum().item(), 4))
print("Predicted token ID:     ", next_token.item())

# ======================================================================
# Step 5: Decode
# ======================================================================
generated_ids = [next_token.item()]

for step in range(16):
    token_in = next_token.reshape(1, 1)  # only the newest token
    h = model.model.embed_tokens(token_in) * (args.hidden_size ** 0.5)
    for layer, cache in zip(model.layers, caches):
        mask = create_attention_mask(h, cache)
        h, *_ = layer(h, mask=mask, cache=cache)

    h = model.model.norm(h)
    logits = model.model.embed_tokens.as_linear(h)
    # Greedy pick: soft-cap and softmax don't change which score is highest, so skip them
    next_token = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(next_token)
    generated_ids.append(next_token.item())

print(f"Generated {len(generated_ids)} token IDs:", generated_ids)
for i, cache in enumerate(caches):
    print(f"Layer {i} | cache={type(cache).__name__:<15} | "
          f"offset={cache.offset} | K_buf={tuple(cache.state[0].shape)}")
