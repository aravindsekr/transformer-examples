import mlx.core as mx
from mlx_lm.models import gemma4_text

args = gemma4_text.ModelArgs(
    model_type="gemma4_text",
    # 1. Core Transformer dimensions (maps directly to the diagram above)
    vocab_size=512,
    hidden_size=128,
    num_hidden_layers=6,
    intermediate_size=256,
    num_attention_heads=4,
    head_dim=32,
    # 2. Gemma 4 attention upgrades (alternating local & global layers)
    num_key_value_heads=2,
    global_head_dim=64,
    num_global_key_value_heads=1,
    attention_k_eq_v=True,
    sliding_window=16,
    sliding_window_pattern=3,  # layers: s, s, F, s, s, F
    # 3. Gemma 4 parallel Mixture-of-Experts (MoE)
    enable_moe_block=True,
    num_experts=4,
    top_k_experts=2,
    moe_intermediate_size=64,
    # 4. Extra Gemma 4 optimizations turned off for now
    num_kv_shared_layers=0,
    hidden_size_per_layer_input=0,
    vocab_size_per_layer_input=512,
)

model = gemma4_text.Model(args)

from mlx.utils import tree_flatten

total_params = sum(v.size for _, v in tree_flatten(model.parameters()))
print(f"Total parameters: {total_params:,}\n")

for i, layer in enumerate(model.layers):
    attn = layer.self_attn

    # Linear weights in MLX are stored as (out_features, in_features)
    q_shape = tuple(attn.q_proj.weight.shape)
    k_shape = tuple(attn.k_proj.weight.shape)
    o_shape = tuple(attn.o_proj.weight.shape)

    # Full layers omit v_proj when attention_k_eq_v=True and reuse K as V
    v_proj = getattr(attn, "v_proj", None)
    v_shape = tuple(v_proj.weight.shape) if v_proj is not None else "reuses K"

    print(f"Layer {i} | Q={q_shape} | K={k_shape} | V={v_shape} | O={o_shape}")

print("Before eval:", mx.get_active_memory(), "bytes") # 0 bytes of weight buffers

mx.eval(model.parameters())
print("After eval: ", mx.get_active_memory(), "bytes")  # Actual weights allocated in unified memory

# settle down the memory buffer
mx.synchronize()
# Toy vocabulary subset matching vocab_size=512
vocab = {"<bos>": 2, "The": 10, "cat": 42, "sat": 7}
prompt = ["<bos>", "The", "cat", "sat"]

# Wrap in an outer list to add the batch dimension -> shape: (batch=1, seq_len=4)
tokens = mx.array([[vocab[t] for t in prompt]])
print("Input token IDs:", tokens.tolist(), "| shape:", tuple(tokens.shape))

mx.eval(tokens)
mx.synchronize()
before_embed = mx.get_active_memory()

h = model.model.embed_tokens(tokens)
# Gemma scales embeddings by sqrt(hidden_size) before Layer 0
h = h * (args.hidden_size ** 0.5)
h_emb = h
print("After embedding:", tuple(h.shape))

mx.eval(h)
mx.synchronize()
after_embed = mx.get_active_memory()
print(f"h.nbytes: {h.nbytes} | active memory delta: {after_embed - before_embed} bytes")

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

from mlx_lm.models.base import create_attention_mask

# Allocates 6 caches: RotatingKVCache for sliding layers, KVCache for full layers
caches = model.make_cache()

for i, (layer, cache) in enumerate(zip(model.layers, caches)):
    # Builds the causal mask so each token only attends to itself and earlier tokens
    mask = create_attention_mask(h, cache)

    # gemma4_text layers return a tuple (hidden_state, ...), so unpack the tensor first
    h, *_ = layer(h, mask=mask, cache=cache)

    # cache.state exposes the backing (K, V) buffers; cache.offset tracks filled tokens
    k_buf = cache.state[0]
    print(
        f"Layer {i} | hidden={tuple(h.shape)} | "
        f"cache={type(cache).__name__:<15} | offset={cache.offset} | K_buf={tuple(k_buf.shape)}"
    )

## Manually running attention by hand for inspection
layer0 = model.layers[0]
attn = layer0.self_attn
B, T, _ = h_emb.shape  # (1, 4, 128)

# 1. Pre-attention RMSNorm (sandwich norm starts BEFORE attention)
x = layer0.input_layernorm(h_emb)

# 2. Project into Q (4 heads × 32) and K (2 KV heads × 32), then reshape to (B, heads, T, head_dim)
q = attn.q_proj(x).reshape(B, T, args.num_attention_heads, args.head_dim).transpose(0, 2, 1, 3)
k = attn.k_proj(x).reshape(B, T, args.num_key_value_heads, args.head_dim).transpose(0, 2, 1, 3)

# 3. Gemma 4 specifics: apply QK-Norm and Rotary Positional Embeddings (RoPE)
q = attn.rope(attn.q_norm(q))
k = attn.rope(attn.k_norm(k))

# 4. GQA expansion: repeat each of the 2 K heads twice to pair with the 4 Q heads
k = mx.repeat(k, repeats=args.num_attention_heads // args.num_key_value_heads, axis=1)

# 5. Scaled dot-product scores: (1, 4, 4, 32) @ (1, 4, 32, 4) -> (1, 4, 4, 4)
# Textbook attention divides by sqrt(head_dim); Gemma 4 uses attn.scale after QK-Norm
scale = getattr(attn, "scale", args.head_dim ** -0.5)
scores = (q @ k.transpose(0, 1, 3, 2)) * scale

# 6. Causal mask: set future positions (upper triangle) to -inf so softmax turns them into 0.0
causal_mask = mx.triu(mx.full((T, T), -1e9), k=1)
attn_weights = mx.softmax(scores + causal_mask, axis=-1)
mx.eval(attn_weights)

print("Attention weights shape (B, heads, T, T):", tuple(attn_weights.shape))
print("\nHead 0 attention weights:")
print("        " + "  ".join(f"{tok:>6}" for tok in prompt))
for tok, row in zip(prompt, attn_weights[0, 0].tolist()):
    print(f"{tok:>6}  " + "  ".join(f"{w:6.2f}" for w in row))

h = model.model.norm(h)

# Weight tying: reuse the embedding matrix (512, 128) as the LM head
logits = model.model.embed_tokens.as_linear(h)
print("Full logits shape:", tuple(logits.shape))

# Only the last token position has attended to the full prompt
next_token_logits = logits[:, -1, :]
probs = mx.softmax(next_token_logits, axis=-1)
next_token = mx.argmax(probs, axis=-1)

# Execute the lazy MLX graph on Apple Silicon
mx.eval(next_token, probs)

print("Next-token logits shape:", tuple(next_token_logits.shape))
print("Probabilities sum:      ", round(probs.sum().item(), 4))
print("Predicted token ID:     ", next_token.item())

generated_ids = [next_token.item()]

for step in range(16):
    # Feed only the single newest token -> shape: (batch=1, seq_len=1)
    token_in = next_token.reshape(1, 1)
    h = model.model.embed_tokens(token_in) * (args.hidden_size ** 0.5)

    for layer, cache in zip(model.layers, caches):
        # With seq_len=1, the new token can attend to all cached past keys
        mask = create_attention_mask(h, cache)
        h, *_ = layer(h, mask=mask, cache=cache)

    h = model.model.norm(h)
    logits = model.model.embed_tokens.as_linear(h)

    # Greedy pick: argmax on raw logits gives the same winner as softmax + argmax
    next_token = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(next_token)
    generated_ids.append(next_token.item())

    if step == 0:
        print("Decode hidden shape (single token):", tuple(h.shape))

print(f"\nGenerated {len(generated_ids)} token IDs:", generated_ids)
print("\nKV cache state after 20 total tokens (4 prefill + 16 decode):")
for i, cache in enumerate(caches):
    k_buf = cache.state[0]
    print(
        f"Layer {i} | cache={type(cache).__name__:<15} | "
        f"offset={cache.offset} | K_buf={tuple(k_buf.shape)}"
    )
